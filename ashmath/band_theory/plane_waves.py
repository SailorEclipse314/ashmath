"""Electrons that are nearly free, and a row of square barriers."""

from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..solid_state_physics.lattices import angstrom, combined, dot, dual, length, points_within
from ..solid_state_physics.zones import hermitian_values
from ..stochastic_processes.chances import _count_of
from .structures import BandStructure, SWING

__all__ = ["PlaneWaveBands", "KronigPenney"]

RYDBERG = SWING / 0.529177210544 ** 2 / 2
# The side of the cell in angstrom, and the symmetric potential for |G|^2 = 3, 8, 11 and the antisymmetric one for 3, 4, 11, in rydbergs (Cohen and Bergstresser, 1966)
_COHEN = {"Si": (5.43, -0.21, 0.04, 0.08, 0, 0, 0), "Ge": (5.66, -0.23, 0.01, 0.06, 0, 0, 0), "Sn": (6.49, -0.20, 0.00, 0.04, 0, 0, 0),
          "GaP": (5.44, -0.22, 0.03, 0.07, 0.12, 0.07, 0.02), "GaAs": (5.64, -0.23, 0.01, 0.06, 0.07, 0.05, 0.01), "AlSb": (6.13, -0.21, 0.02, 0.06, 0.06, 0.04, 0.02),
          "InP": (5.86, -0.23, 0.01, 0.06, 0.07, 0.05, 0.01), "GaSb": (6.12, -0.22, 0.00, 0.05, 0.06, 0.05, 0.01), "InAs": (6.04, -0.22, 0.00, 0.05, 0.08, 0.05, 0.03),
          "InSb": (6.48, -0.20, 0.00, 0.04, 0.06, 0.05, 0.01), "ZnS": (5.41, -0.22, 0.03, 0.07, 0.24, 0.14, 0.04), "ZnSe": (5.65, -0.23, 0.01, 0.06, 0.18, 0.12, 0.03),
          "ZnTe": (6.07, -0.22, 0.00, 0.05, 0.13, 0.10, 0.01), "CdTe": (6.41, -0.20, 0.00, 0.04, 0.15, 0.09, 0.04)}


class PlaneWaveBands(BandStructure):
    """Electrons that are nearly free, in a potential that repeats.

    Parameters
    ----------
    lattice : CrystalLattice, number or list
        The lattice. A number is the length of the cell of a chain, and two vectors with two parts make a flat crystal. Lengths are in angstrom.
    potential : dict or function, optional
        The parts of the potential in eV: V(r) is the sum of ``V_G*exp(i*G.r)``. A dict has ``{(h, k, l): V}`` with the numbers of planes of the usual cell, or one number for a chain, and counts for all
        that are the same by the symmetry of the lattice. A function takes those numbers and gives V, also a complex one. Without it electrons are free.
    bands : int, optional
        How many bands to give.
    cutoff : number, optional
        Waves with more kinetic energy than this are left out, in eV. By default there are about 50 for three directions.
    spins : int, optional
        How many electrons fit in each state.

    Raises
    ------
    ValueError
        If there are fewer waves than bands.

    See Also
    --------
    PlaneWaveBands.material : 14 semiconductors.
    TightBinding : Electrons that sit on atoms.
    hill_bands : The bands of any potential in one direction, with more digits.

    Examples
    --------
    >>> free = PlaneWaveBands(2, bands=3)
    >>> [round(E, 4) for E in free.energies("X")]                               # hbar^2*k^2/(2*m), folded into the first zone
    [9.4008, 9.4008, 84.6068]
    >>> weak = PlaneWaveBands(2, {1: "0.5"}, bands=3)
    >>> round(weak.gap(2).size, 3)                                                # twice the part of the potential
    1
    """

    _rough = 8

    def __init__(self, lattice, potential=None, bands=8, cutoff=None, spins=2):
        self._frame(lattice)
        self.spins, self._count = _count_of(spins, "spins", 1), _count_of(bands, "bands", 1)
        size = (6 * floats.pi ** 2 * 50 / abs(float(dot(self._vectors[0], _cross(self._vectors[1], self._vectors[2]))))) ** (1 / 3) if self._d == 3 else \
            (8 if self._d == 1 else 4.5) * max(length(b) for b in self._up[:self._d])
        self._most = SWING / 2 * size ** 2 if cutoff is None else float(_real(cutoff, "the cutoff"))
        rows = self._rows = dual(self._cell)
        # waves as numbers of planes of the usual cell, from steps along the vectors of the smallest one
        self._step_planes = [[round(dot([x / (2 * floats.pi) for x in b], a)) for a in self._cell] for b in self._up]
        self._parts, self._rule = {}, None
        if callable(potential):
            self._rule = potential
        elif potential:
            turns = [R for _, R in _all_turns(self)]
            for planes, V in potential.items():
                planes = tuple(planes) if hasattr(planes, "__iter__") else (planes,)
                if len(planes) != self._d:
                    raise ValueError(f"a part of the potential needs {self._d} whole number{'s' if self._d > 1 else ''}")
                g = combined([*planes] + [0] * (3 - self._d), rows)
                for R in turns:
                    there = [dot(row, g) for row in R]
                    self._parts[tuple(round(dot(there, a)) for a in self._cell)[:self._d]] = complex(_real(V, "the potential"))
                    self._parts[tuple(-round(dot(there, a)) for a in self._cell)[:self._d]] = complex(_real(V, "the potential"))
        if len(self._waves_near([0.0] * 3)) < self._count:
            raise ValueError("there are fewer waves than bands. Raise the cutoff")

    @classmethod
    def material(cls, name, bands=8, cutoff=None):
        """A semiconductor with the empirical pseudopotential of Cohen and Bergstresser (1966), which has only three or six numbers.

        Parameters
        ----------
        name : str
            "Si", "Ge", "Sn", "GaP", "GaAs", "AlSb", "InP", "GaSb", "InAs", "InSb", "ZnS", "ZnSe", "ZnTe" or "CdTe".
        bands : int, optional
            How many bands to give. 8 electrons for each cell fill 4 of them.
        cutoff : number, optional
            Waves with more kinetic energy than this are left out, in eV.

        Returns
        -------
        PlaneWaveBands
            The bands.

        Raises
        ------
        ValueError
            If there is no such crystal.

        Notes
        -----
        The spin isn't felt, which matters for heavy atoms such as Te. Gaps are right to a few tenths of an eV.

        Examples
        --------
        >>> silicon = PlaneWaveBands.material("Si")
        >>> E = silicon.energies("G")
        >>> round(E[3] - E[0], 1), round(E[4] - E[3], 1)                         # how wide the filled bands are, and the step to the empty ones
        (12.7, 3.4)
        """
        if name not in _COHEN:
            raise ValueError(f"{name!r} isn't one of {', '.join(_COHEN)}")
        a, *parts = _COHEN[name]
        even, odd = dict(zip((3, 8, 11), parts)), dict(zip((3, 4, 11), parts[3:]))

        def potential(h, k, l):
            size, angle = h * h + k * k + l * l, floats.pi * (h + k + l) / 4
            return complex(even.get(size, 0) * floats.cos(angle), odd.get(size, 0) * floats.sin(angle)) * RYDBERG
        from ..solid_state_physics.lattices import CrystalLattice
        return cls(CrystalLattice("fcc", a), potential, bands, cutoff)

    def _waves_near(self, k):
        """The numbers and vectors G of all waves k + G with little energy."""
        reach = floats.sqrt(2 * self._most / SWING)
        found = points_within(self._up, reach * (1 + 1e-9), [-x for x in k])
        return [(tuple(sum(c * row[i] for c, row in zip(steps, self._step_planes)) for i in range(self._d)), g) for steps, g in found if not any(steps[self._d:])]

    def _part(self, planes):
        if self._rule is not None and planes not in self._parts:
            self._parts[planes] = complex(Num(self._rule(*planes)))
        return self._parts.get(planes, 0j)

    def _built(self, waves):
        """The potential between these waves."""
        return [[self._part(tuple(x - y for x, y in zip(a, b))) for b, _ in waves] for a, _ in waves]

    def _with(self, V, waves, k):
        H = [list(row) for row in V]
        for i, (_, g) in enumerate(waves):
            H[i][i] += SWING / 2 * sum([(x + y) ** 2 for x, y in zip(k, g)])
        return H

    def _matrix(self, k):
        waves = self._waves_near(k)
        return self._with(self._built(waves), waves, k)

    def _values(self, k):
        return hermitian_values(self._matrix(k))[:self._count]

    def _near(self, k):
        waves = self._waves_near(k)
        V = self._built(waves)
        return lambda q: hermitian_values(self._with(V, waves, q))[:self._count]

    def _slopes(self, k):
        from ..solid_state_physics.zones import hermitian_states
        waves = self._waves_near(k)
        values, vectors = hermitian_states(self._with(self._built(waves), waves, k))
        out = []
        for v in vectors[:self._count]:
            shares = [x.real ** 2 + x.imag ** 2 for x in v]
            out.append([SWING * sum([s * (k[i] + g[i]) for s, (_, g) in zip(shares, waves)]) for i in range(self._d)])
        return values[:self._count], out


def _cross(a, b):
    from ..solid_state_physics.lattices import cross
    return cross(a, b)


def _all_turns(crystal):
    """The symmetries of the lattice that leave the directions without repetition alone."""
    from ..solid_state_physics.lattices import _turns
    return [(None, R) for R in _turns(tuple(map(tuple, crystal._vectors))) if all(abs(R[i][k] - (i == k)) < 1e-9 for i in range(3) for k in range(3) if i >= crystal._d or k >= crystal._d)]


class KronigPenney(BandStructure):
    """An electron in an endless row of square barriers, solved exactly (Kronig and Penney, 1931).

    Parameters
    ----------
    period : number, str or Quantity
        The distance from one barrier to the next, in angstrom.
    width : number, str or Quantity
        How thick each is, in angstrom.
    height : number
        How high each is, in eV. Below 0 they are wells.
    bands : int, optional
        How many bands to give.
    mass : number, optional
        The mass of the electron, in masses of a free one.

    Raises
    ------
    ValueError
        If the barriers are thicker than the period.

    See Also
    --------
    band_spectrum, hill_bands : Other potentials that repeat.
    transmission : One barrier, or a few.
    PlaneWaveBands : Nearly free electrons.

    Notes
    -----
    Energies are allowed where ``|discriminant(E)|`` is at most 1, and it's cos(k*period) there.

    Examples
    --------
    >>> row = KronigPenney(10, 2, 3, bands=3)
    >>> [[round(E, 4) for E in row.band_range(n)] for n in range(3)]
    [[0.2987, 0.4076], [1.1685, 1.6254], [2.5575, 3.6392]]
    >>> row.gap(2).direct, round(row.discriminant("0.35"), 4)
    (True, -0.0637)
    """

    def __init__(self, period, width, height, bands=4, mass=1):
        self._frame(angstrom(period, "the period"))
        self._period, self._width = float(self._vectors[0][0]), angstrom(width, "the width")
        self._height, self._heavy = float(_real(height, "the height")), float(_real(mass, "the mass"))
        if self._width >= self._period:
            raise ValueError("the barriers must be thinner than the period")
        if self._heavy <= 0:
            raise ValueError("the mass must be above 0")
        self.spins, self._count, self._between = 2, _count_of(bands, "bands", 1), None

    def _through(self, E):
        """The matrix of one period for (u, u'), and how often a wave that starts with 0 is 0 again."""
        (a, b, c, d), zeros, u, v = (1.0, 0.0, 0.0, 1.0), 0, 0.0, 1.0
        for wide, V in ((self._width, self._height), (self._period - self._width, 0.0)):
            q2 = 2 * self._heavy * (E - V) / SWING
            if abs(q2) * wide * wide < 1e-14:
                m = (1.0, wide, 0.0, 1.0)
            elif q2 > 0:
                q = floats.sqrt(q2)
                m = (floats.cos(q * wide), floats.sin(q * wide) / q, -q * floats.sin(q * wide), floats.cos(q * wide))
            else:
                q = floats.sqrt(-q2)
                m = (floats.cosh(q * wide), floats.sinh(q * wide) / q, q * floats.sinh(q * wide), floats.cosh(q * wide))
            new = (m[0] * u + m[1] * v, m[2] * u + m[3] * v)
            if q2 > 0:
                start = floats.atan2(q * u, v) % floats.pi
                zeros += floats.floor((start + q * wide) / floats.pi)
            elif u * new[0] < 0:
                zeros += 1
            (u, v), (a, b, c, d) = new, (m[0] * a + m[1] * c, m[0] * b + m[1] * d, m[2] * a + m[3] * c, m[2] * b + m[3] * d)
        return (a + d) / 2, zeros

    def _dividers(self):
        """Energies that lie in the gaps, one in each: those of waves that are 0 at the start of every barrier."""
        if self._between is None:
            self._between, low = [], min(0.0, self._height) - 1e-9
            for n in range(self._count):
                high = low + 1.0
                while self._through(high)[1] <= n:
                    high = low + 2 * (high - low)
                a, b = low, high
                while b - a > 1e-15 * max(1.0, abs(b)):
                    middle = (a + b) / 2
                    if middle in (a, b):
                        break
                    if self._through(middle)[1] > n:
                        b = middle
                    else:
                        a = middle
                self._between.append((a + b) / 2)
                low = a
        return self._between

    def discriminant(self, energy):
        """cos(k*period) for an energy in eV. Energies where it's above 1 or below -1 are forbidden."""
        return _rounded(Num(self._through(float(_real(energy, "the energy")))[0]), 12, 1)

    def _values(self, k):
        aim, low, out = floats.cos(k[0] * self._period), min(0.0, self._height) - 1e-9, []
        for n, high in enumerate(self._dividers()):
            a, b, sign = low, high, 1 if n % 2 == 0 else -1          # it falls in the first band, and rises in the second
            for _ in range(80):
                middle = (a + b) / 2
                if middle in (a, b):
                    break
                if sign * (self._through(middle)[0] - aim) > 0:
                    a = middle
                else:
                    b = middle
            out.append((a + b) / 2)
            low = high
        return out

    def _slopes(self, k):
        values = self._values(k)
        return values, [self._slope(self._values, k, n) for n in range(len(values))]

    def hamiltonian(self, k):
        """There is no matrix here: the bands come from ``discriminant``."""
        raise ValueError("a row of barriers has no matrix, as its energies are exact")

    def states(self, k):
        """There are no orbitals here, only energies."""
        raise ValueError("a row of barriers has no orbitals")
