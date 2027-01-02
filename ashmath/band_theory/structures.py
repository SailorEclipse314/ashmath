"""Energies of electrons for each wave vector, and what follows from them: velocities, effective masses, gaps and Fermi energies."""

from ..constants import bohr_radius, elementary_charge, hartree_energy, reduced_planck_constant
from ..core import float_functions as floats
from ..core.matrix import det, inverse, Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _real, _rounded
from ..solid_state_physics.lattices import length
from ..solid_state_physics.zones import DensityOfStates, hermitian_states, hermitian_values, neat_phase, Waves
from ..stochastic_processes.chances import _count_of

__all__ = ["BandStructure", "BandGap"]

# hbar^2/m_e in eV*angstrom^2, and eV*angstrom/hbar in m/s
SWING = float(hartree_energy.to("eV").value * bohr_radius.to("angstrom").value ** 2)
SPEED = float(elementary_charge.value / reduced_planck_constant.value) * 1e-10


class BandGap:
    """The energies without states between the filled bands and the empty ones.

    Attributes
    ----------
    size : Num
        How wide it is in eV. 0 for metals, where the bands overlap.
    direct : bool
        Whether the highest filled and the lowest empty state have the same wave vector. Such crystals shine well.
    top, bottom : Num
        The highest filled energy and the lowest empty one, in eV. In a metal the top is above the bottom.
    top_wave, bottom_wave : Vector
        Where they are, in 1/angstrom. There can be more such places, by symmetry.
    optical : Num
        The smallest step straight up, without a change of the wave vector, in eV.

    See Also
    --------
    BandStructure.gap : Finds it.

    Examples
    --------
    >>> gap = TightBinding([[1]], [0, 0.5], [(0, 1, 0, -1), (0, 1, -1, -0.5)]).gap(2)        # a chain with strong and weak bonds
    >>> gap, gap.direct, gap.top_wave
    (<BandGap: 1, direct>, True, Vector(3.1415926536))
    """

    def __init__(self, top, top_wave, bottom, bottom_wave, optical, same, size):
        self.top, self.bottom, self.optical = (_rounded(Num(x), 9, size) for x in (top, bottom, optical))
        # a tip where two bands touch is only found to about 1e-7
        self.size = _rounded(Num(bottom - top if bottom - top > 1e-6 * size else 0.0), 9, size)
        self.top_wave, self.bottom_wave = (Vector(*(_rounded(Num(x), 6, 1) if abs(x) < 1e-5 else _rounded(Num(x), 11) for x in k)) for k in (top_wave, bottom_wave))
        self.direct = same

    def __repr__(self):
        return f"<BandGap: {float(self.size):.5g}, {'direct' if self.direct else 'indirect'}>" if self.size else "<BandGap: none, a metal>"


class BandStructure(Waves):
    """The energies of electrons in a crystal, from a matrix for each wave vector.

    Parameters
    ----------
    lattice : CrystalLattice, number or list
        The lattice. A number is the length of the cell of a chain, and two vectors with two parts make a flat crystal. Lengths are in angstrom.
    hamiltonian : function
        Takes the parts of the wave vector in 1/angstrom and gives a Hermitian matrix (or one number), in eV. It must have the same eigenvalues for waves that differ by a reciprocal vector.
    spins : int, optional
        How many electrons fit in each state: 2, or 1 if the matrix tells the spins apart.

    Raises
    ------
    ValueError
        If the matrix isn't Hermitian.

    See Also
    --------
    TightBinding : Electrons that jump between atoms.
    PlaneWaveBands : Electrons that are nearly free.
    KronigPenney : A row of square barriers.

    Notes
    -----
    Everything is worked out with ordinary 16-digit numbers. Energies are in eV and lengths in angstrom, so masses come out right. For models without units take them as they are.

    Examples
    --------
    >>> graphene = BandStructure([[1, 0], [0.5, sqrt(3)/2]], lambda x, y: [[0, 1 + exp(I*x) + exp(I*(x/2 + sqrt(3)/2*y))], [1 + exp(-I*x) + exp(-I*(x/2 + sqrt(3)/2*y)), 0]])
    >>> graphene.energies([0, 0]), graphene.gap(2)
    ([-3, 3], <BandGap: none, a metal>)
    """

    _label = "energy in eV"

    def __init__(self, lattice, hamiltonian, spins=2):
        self._frame(lattice)
        self.spins = _count_of(spins, "spins", 1)
        self._given = hamiltonian
        H = self._matrix([0.1234, 0.2345 * (self._d > 1), 0.0567 * (self._d > 2)])
        size = max(abs(x) for row in H for x in row) or 1.0
        if any(len(row) != len(H) for row in H) or any(abs(H[i][k] - H[k][i].conjugate()) > 1e-9 * size for i in range(len(H)) for k in range(i + 1)):
            raise ValueError("the matrix must be Hermitian")

    def __repr__(self):
        return f"<{type(self).__name__}: {len(self._values([0.0] * 3))} bands in {self._d} dimension{'s' if self._d > 1 else ''}>"

    # ----- the parts that subclasses change -----

    def _matrix(self, k):
        H = self._given(*(Num(x) for x in k[:self._d]))
        H = H.entries if isinstance(H, Matrix) else H if isinstance(H, (list, tuple)) else [[H]]
        return [[complex(Num(x)) for x in row] for row in H]

    def _values(self, k):
        return hermitian_values(self._matrix(k))

    def _slopes(self, k):
        """(energies, gradient of each), from how the matrix changes."""
        values, vectors = hermitian_states(self._matrix(k))
        h, out = self._step(), [[] for _ in values]
        for i in range(self._d):
            at = [self._matrix([x + s * h * (i == j) for j, x in enumerate(k)]) for s in (-2, -1, 1, 2)]
            change = [[(a - 8 * b + 8 * c - e) / (12 * h) for a, b, c, e in zip(*rows)] for rows in zip(*at)]
            for v, slope in zip(vectors, out):
                slope.append(sum([(a.conjugate() * sum([x * b for x, b in zip(row, v)])).real for a, row in zip(v, change)]))
        return values, out

    # ----- at one wave vector -----

    def _band(self, k, band):
        band = _count_of(band, "band")
        values = self._values(k)
        if band >= len(values):
            raise ValueError(f"there are only {len(values)} bands")
        return band, values

    def hamiltonian(self, k):
        """The matrix for a wave vector, or for a point with a name such as "X".

        >>> TightBinding.neighbors("chain", [-1]).hamiltonian("X").entries
        ((2,),)
        """
        H = self._matrix(self._wave(k))
        size = max(abs(x) for row in H for x in row) or 1.0
        return Matrix([[_rounded(Num(x.real), 12, size) + _rounded(Num(0, x.imag), 12, size) for x in row] for row in H])

    def energies(self, k):
        """The energies for a wave vector or a point with a name, the lowest first.

        >>> TightBinding.neighbors("square", [-1]).energies([1, 0]), TightBinding.neighbors("square", [-1]).energies("M")
        ([-3.0806046117], [4])
        """
        values, size = self._values(self._wave(k)), self._size()
        return [_rounded(Num(x), 11, size) for x in values]

    def states(self, k):
        """[(energy, state)] for a wave vector. A state has the share of each orbital, with a phase that you can choose freely."""
        values, vectors = hermitian_states(self._matrix(self._wave(k)))
        size = self._size()
        return [(_rounded(Num(e), 11, size), Vector(*(_rounded(Num(x.real), 11, 1) + _rounded(Num(0, x.imag), 11, 1) for x in neat_phase(v)))) for e, v in zip(values, vectors)]

    def velocity(self, k, band=0):
        """How fast an electron moves in a state: the slope of the band divided by hbar.

        Parameters
        ----------
        k : str, number or list
            The wave vector, or the name of a point.
        band : int, optional
            Which band, with 0 for the lowest.

        Returns
        -------
        Vector
            In m/s.

        Raises
        ------
        ValueError
            If another band has the same energy there.

        Examples
        --------
        >>> TightBinding.neighbors("honeycomb", ["-2.7"], a="2.46").velocity([0.86, 1.475], 1)[0]      # near the tip of a cone of graphene
        878416
        """
        k = self._wave(k)
        band, _ = self._band(k, band)
        values, slopes = self._slopes(k)
        slope = slopes[band]
        if any(abs(x - values[band]) < 1e-9 * self._size() for n, x in enumerate(values) if n != band) and max(map(abs, slope)) > 1e-6 * self._size():
            raise ValueError("bands touch here, so this state has no velocity of its own")
        return Vector(*(_rounded(Num(x * SPEED), 7, 1e-3 * SPEED) for x in slope))

    def effective_mass(self, k, band=0, direction=None):
        """The mass that an electron seems to have for forces from outside, in masses of a free one: hbar^2 over the curvature of the band.

        Parameters
        ----------
        k : str, number or list
            The wave vector, or the name of a point. Most useful where a band is lowest or highest.
        band : int, optional
            Which band, with 0 for the lowest.
        direction : list, optional
            Only along this direction. Where bands touch, this is the only way.

        Returns
        -------
        Num or Matrix
            A number for chains and along a direction, and else a matrix. It's below 0 at the top of a band, where holes have the same mass with a plus.

        Raises
        ------
        ValueError
            If other bands have the same energy there and there is no direction, or the band has no curvature.

        Examples
        --------
        >>> silicon = TightBinding.material("Si")
        >>> round(silicon.effective_mass("G", 3, [1, 0, 0]), 2), round(silicon.effective_mass("G", 3, [1, 1, 1]), 2)     # heavy holes
        (-0.39, -0.77)
        """
        k = self._wave(k)
        band, values = self._band(k, band)
        f = self._near(k)
        size = SWING * length(self._vectors[0]) ** -2
        if direction is not None:
            way = self._wave(direction)
            if not length(way):
                raise ValueError("the direction can't be 0")
            return _mass(self._curvature(f, k, band, [x / length(way) for x in way]), size)
        others = [abs(values[band] - x) for n, x in enumerate(values) if n != band]
        if others and min(others) < 1e-7 * max(map(abs, values)):
            raise ValueError("bands touch here, so the mass depends on the direction. Give one")
        C = self._curvature(f, k, band)
        if self._d == 1:
            return _mass(C[0][0], size)
        C = Matrix([[_rounded(Num(x / SWING), 8, max(abs(y) for row in C for y in row) / SWING) for x in row] for row in C])
        if abs(det(C)) < Num("1e-7") * max(abs(x) for row in C.entries for x in row) ** self._d:
            raise ValueError("the band is flat in some direction, so the mass is infinite there. Give a direction")
        M = inverse(C).entries
        size = max(abs(x) for row in M for x in row)
        return Matrix([[_rounded(x, 6, size) for x in row] for row in M])

    # ----- all together -----

    def density_of_states(self, points=None):
        """How many states there are at each energy, for each eV and each cell, with all spins.

        Parameters
        ----------
        points : int, optional
            How many points the grid has in each direction. By default 600, 60 or 16 for one, two or three directions. More are better and slower.

        Returns
        -------
        DensityOfStates
            A function of the energy, with count(energy) and energy_with(count).

        Examples
        --------
        >>> dos = TightBinding.neighbors("sc", [-1]).density_of_states(20)
        >>> round(dos.count(0), 9), round(dos(0), 2)
        (1, 0.29)
        """
        _, parts, values = self._grid(self._points_for(points))
        return DensityOfStates(self._d, parts, values, self.spins)

    def fermi_energy(self, electrons, points=None):
        """The energy up to which the states are full at absolute zero, in eV. In a gap it's the middle.

        >>> TightBinding.neighbors("honeycomb", [-1]).fermi_energy(2)
        0
        """
        electrons = float(_real(electrons, "the number of electrons"))
        if not 0 < electrons < self.spins * len(self._values([0.0] * 3)):
            raise ValueError("so many electrons don't fit")
        return self.density_of_states(points).energy_with(electrons)

    def band_range(self, band=0, points=None):
        """(lowest, highest) energy of a band in eV, found exactly and not only on a grid.

        >>> TightBinding.neighbors("triangular", [-1]).band_range()
        (-6, 3)
        """
        band, values = self._band([0.0] * 3, band)
        points = self._few_points(points)
        low, high = self._edge(band, 1, points)[0], -self._edge(band, -1, points)[0]
        return tuple(_rounded(Num(x), 9, max(abs(low), abs(high))) for x in (low, high))

    def gap(self, electrons, points=None):
        """The gap between full and empty bands.

        Parameters
        ----------
        electrons : int
            How many electrons each cell has.
        points : int, optional
            How many points the first grid has in each direction. The edges are then found exactly.

        Returns
        -------
        BandGap
            Its size, where its edges are, and whether it's direct.

        Raises
        ------
        ValueError
            If so many electrons can't fill whole bands.

        Examples
        --------
        >>> TightBinding.material("GaAs").gap(8), TightBinding.material("Si").gap(8)
        (<BandGap: 1.55, direct>, <BandGap: 1.1713, indirect>)
        """
        electrons = _count_of(electrons, "electrons", 1)
        if electrons % self.spins:
            raise ValueError("so many electrons can't fill whole bands, so this is a metal")
        band, values = self._band([0.0] * 3, electrons // self.spins)
        points = self._few_points(points)
        top, up = self._edge(band - 1, -1, points)
        bottom, low = self._edge(band, 1, points)
        between = [x - y for x, y in zip(low, up)]
        whole = [sum(x * y for x, y in zip(between, v)) / (2 * floats.pi) for v in self._vectors]
        near = max(map(length, self._up[:self._d])) * 1e-4
        # the same place, also if only by a reciprocal vector
        same = length([x - sum(round(c) * b[i] for c, b in zip(whole, self._up)) for i, x in enumerate(between)]) < near
        at_top, at_bottom = self._values(up), self._values(low)
        same = same or at_top[band] - bottom < 1e-9 * (1 + abs(bottom)) or -top - at_bottom[band - 1] < 1e-9 * (1 + abs(top))
        optical = min(v[band] - v[band - 1] for v in self._grid(points)[2] + [at_top, at_bottom])
        size = max(map(abs, values)) or 1.0
        return BandGap(-top, up[:self._d], bottom, low[:self._d], optical, same, size)


def _mass(curvature, size):
    if abs(curvature) < 1e-8 * max(size, 1e-6):
        raise ValueError("the band is flat in this direction, so the mass is infinite")
    return _rounded(Num(SWING / curvature), 6)
