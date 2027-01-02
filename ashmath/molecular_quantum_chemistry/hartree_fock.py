"""Molecules with many electrons: each electron moves in the mean field of the nuclei and of all others."""

from functools import lru_cache

from ..atomic_physics.atoms import Atom
from ..constants import hartree_energy
from ..core import float_functions as floats
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _rounded
from ..molecular_physics.molecules import Molecule
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of
from . import integrals
from .basis_sets import ANGSTROM, GaussianBasis, nuclear_charge
from .integrals import dot, eigen, product, trace, turned

__all__ = ["MolecularHartreeFock"]

DEBYE = 2.541746473                                                            # one electron times one Bohr radius


def _shown(x, digits=9, size=None):
    return _rounded(Num(x), digits, size)


def _plus(A, B, factor=1.0):
    return [[a + factor * b for a, b in zip(x, y)] for x, y in zip(A, B)]


def _density(C, filled):
    """The density matrix of the first orbitals, which are rows."""
    if not filled:
        return [[0.0] * len(C[0]) for _ in C[0]]
    return product(turned(C[:filled]), C[:filled])


class _Mixer:
    """Finds the mix of the last Fock matrices that is nearest to being finished (Pulay's DIIS)."""

    def __init__(self, most=8):
        self.most, self.matrices, self.errors = most, [], []

    def __call__(self, F, error):
        self.matrices.append(F)
        self.errors.append([c for E in error for row in E for c in row])
        if len(self.matrices) > self.most:
            del self.matrices[0], self.errors[0]
        while len(self.matrices) > 1:
            n = len(self.matrices)
            B = [[dot(x, y) for y in self.errors] for x in self.errors]
            size = B[-1][-1] or 1.0
            weights = _solved([[c / size for c in row] + [1.0] for row in B] + [[1.0] * n + [0.0]], [0.0] * n + [1.0])
            if weights and sum(map(abs, weights[:n])) < 1e4:
                out = [[[0.0] * len(M) for _ in M] for M in F]
                for w, old in zip(weights, self.matrices):
                    out = [_plus(a, b, w) for a, b in zip(out, old)]
                return out
            del self.matrices[0], self.errors[0]
        return F


def _solved(A, b):
    """Gauss's method, or None if it doesn't work."""
    n, A = len(b), [row + [c] for row, c in zip(A, b)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(A[i][k]))
        if abs(A[p][k]) < 1e-14:
            return None
        A[k], A[p] = A[p], A[k]
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            if f:
                A[i] = [x - f * y for x, y in zip(A[i], A[k])]
    x = [0.0] * n
    for k in range(n - 1, -1, -1):
        x[k] = (A[k][n] - dot(A[k][k + 1:n], x[k + 1:])) / A[k][k]
    return x


_ATOMS = {}


def _atom_density(basis, atom):
    """The density matrix (for one spin) of a round atom with as many electrons as its nucleus has protons, for the functions around it."""
    symbol, own = basis.molecule.symbols[atom], [s for s in basis._shells if s.atom == atom]
    key = nuclear_charge(symbol), basis.name
    if key in _ATOMS and basis.name != "its own":
        return _ATOMS[key]
    electrons = {}
    for (_, l), q in Atom(key[0]).configuration._shells.items():
        electrons[l] = electrons.get(l, 0) + q
    first, shells, rows = own[0].first, [], []
    for s in own:
        if s.l in electrons:
            shell = integrals.Shell(s.l, 0, [0.0] * 3, s.a, s.c, s.mix)
            shell.first = len(rows)
            shells.append(shell)
            rows += [(s.l, k, s.first - first + k) for k in range(s.functions)]
    total = sum(s.functions for s in own)
    out = [[0.0] * total for _ in range(total)]
    if shells:
        S, T, V, *_ = integrals.one_electron(shells, [[0.0, 0.0, 0.0, key[0]]])
        h, repulsion = _plus(T, V), integrals.repulsion(shells)
        D, n = [[0.0] * len(rows) for _ in rows], len(rows)
        for step in range(40):
            (J, K), = integrals.fields(repulsion, [D])
            F = _plus(_plus(h, J, 2.0), K, -1.0)
            new = [[0.0] * n for _ in range(n)]
            for l, q in electrons.items():
                for m in range(rows and sum(1 for r in rows if r[0] == l and r[2] - r[1] == next(x[2] - x[1] for x in rows if x[0] == l))):
                    places = [i for i, r in enumerate(rows) if r[0] == l and r[1] == m]
                    X = _root([[S[i][j] for j in places] for i in places])
                    C = product(eigen(product(X, [[F[i][j] for j in places] for i in places], turned(X)))[1], X)
                    left = q / (2 * (2 * l + 1))
                    for c in C:
                        part = min(left, 1.0)
                        left -= part
                        for x, i in zip(c, places):
                            for y, j in zip(c, places):
                                new[i][j] += part * x * y
                        if left <= 0:
                            break
            change = max(abs(a - b) for x, y in zip(D, new) for a, b in zip(x, y))
            D = new if step == 0 else _plus([[0.5 * c for c in row] for row in D], new, 0.5)
            if change < 1e-5:
                break
        for i, (_, _, p) in enumerate(rows):
            for j, (_, _, q) in enumerate(rows):
                out[p][q] = D[i][j]
    _ATOMS[key] = out
    return out


def _root(S, small=1e-7):
    """Rows X with X*S*X^T = 1, without combinations of functions that are nearly 0."""
    values, vectors = eigen(S)
    return [[c / floats.sqrt(v) for c in row] for v, row in zip(values, vectors) if v > small]


class MeanField:
    """What Hartree-Fock and the density functionals have in common."""

    _exchange = 1.0                                                             # how much of the exact one
    _goal = 1e-7
    _word = "Hartree-Fock"

    def __init__(self, molecule, basis="STO-3G", charge=0, multiplicity=None, unrestricted=None, start=None):
        self.basis = molecule if isinstance(molecule, GaussianBasis) else GaussianBasis(molecule, basis)
        self.molecule = self.basis.molecule
        self.charge = int(charge)
        if self.charge != charge:
            raise ValueError("charge must be a whole number")
        self.electrons = sum(self.basis._charges) - self.charge
        if self.electrons < 1:
            raise ValueError("there are no electrons")
        self.multiplicity = 1 + self.electrons % 2 if multiplicity is None else _count_of(multiplicity, "multiplicity", 1)
        alone = self.multiplicity - 1
        if alone > self.electrons or (self.electrons - alone) % 2:
            raise ValueError(f"{self.electrons} electrons can't have the multiplicity {self.multiplicity}, which is one more than the number of unpaired electrons")
        self._filled = (self.electrons + alone) // 2, (self.electrons - alone) // 2
        if unrestricted is False and alone:
            raise ValueError("with unpaired electrons the two spins need their own orbitals")
        self.unrestricted = bool(unrestricted or alone)
        self._prepare()
        self._run(start)

    def _prepare(self):
        pass

    def _options(self):
        return {"charge": self.charge, "multiplicity": self.multiplicity, "unrestricted": self.unrestricted}

    def _again(self, molecule, start=None):
        """The same for atoms at other places. start gives the densities to begin with."""
        return type(self)(self.basis._moved(molecule), start=self._D if start is None else start, **self._options())

    def __repr__(self):
        return f"<{self._word} for {self.molecule.formula} with {self.basis.name}: {self.energy} hartrees>"

    # ----- finding the orbitals -----

    def _guess(self):
        n, D = self.basis.size, None
        D = [[0.0] * n for _ in range(n)]
        for atom in range(len(self.molecule.symbols)):
            places = [s for s in self.basis._shells if s.atom == atom]
            if places:
                first = places[0].first
                for i, row in enumerate(_atom_density(self.basis, atom)):
                    D[first + i][first:first + len(row)] = row
        total = trace(D, self._S)
        out = [[[c * k / total for c in row] for row in D] for k in self._filled]
        return out if self.unrestricted else out[:1]

    def _field(self, D):
        """(energy, one matrix for each spin) without the part of one electron alone."""
        found = integrals.fields(self.basis._repulsion(), D)
        J = found[0][0] if len(D) > 1 else [[2 * c for c in row] for row in found[0][0]]
        if len(D) > 1:
            J = _plus(J, found[1][0])
        whole = 2.0 if len(D) == 1 else 1.0
        energy, out = 0.0, []
        for P, (_, K) in zip(D, found):
            F = _plus(J, K, -self._exchange)
            energy += whole * trace(P, F) / 2
            out.append(F)
        more, extra = self._functional(D)
        if extra:
            out = [_plus(F, V) for F, V in zip(out, extra)]
        return energy + more, out

    def _functional(self, D):
        return 0.0, None

    def _run(self, start):
        basis = self.basis
        S, T, V, *_ = basis._simple()
        self._S, self._h = S, _plus(T, V)
        self._X = _root(S)
        if len(self._X) < self._filled[0]:
            raise ValueError("there are more electrons than places in this basis set")
        places, charges = basis._places, basis._charges
        self.nuclear_repulsion = _shown(sum(charges[i] * charges[j] / floats.dist(places[i], places[j]) for i in range(len(charges)) for j in range(i)), 12)
        # Two spins in the same orbitals would stay there, so they start a bit apart.
        apart = self.unrestricted and self._filled[0] == self._filled[1] and start is None
        for shift, steps in ((0.0, 60), (0.4, 150), (1.5, 400)):
            if self._iterate(start or self._guess(), shift, steps, apart):
                return
        raise ArithmeticError("the orbitals don't settle down. Another shape, multiplicity or basis set may help")

    def _iterate(self, D, shift, steps, apart):
        S, X, mixer, old = self._S, self._X, _Mixer(), None
        whole = 2.0 if len(D) == 1 else 1.0
        XT = turned(X)
        for step in range(steps):
            more, F = self._field(D)
            F = [_plus(self._h, G) for G in F]
            energy = whole * sum(trace(P, self._h) for P in D) + more
            errors = []
            for P, G in zip(D, F):
                half = product(X, G, P, S, XT)
                errors.append([[a - b for a, b in zip(x, y)] for x, y in zip(half, turned(half))])
            error = max(abs(c) for E in errors for row in E for c in row)
            if old is not None and error < self._goal and abs(energy - old) < 1e-9 * max(1.0, abs(energy)):
                self._finish(energy, D, F, step)
                return True
            old = energy
            mixed = mixer(F, errors) if step or not apart else F
            if shift:
                mixed = [_plus(_plus(G, S, shift), product(S, P, S), -shift) for G, P in zip(mixed, D)]
            new = []
            for spin, (G, filled) in enumerate(zip(mixed, self._filled)):
                C = product(eigen(product(X, G, XT))[1], X)
                if apart and step == 0 and filled < len(C):
                    turn = 0.5 if spin else -0.5
                    a, b = C[filled - 1], C[filled]
                    C[filled - 1] = [floats.cos(turn) * x + floats.sin(turn) * y for x, y in zip(a, b)]
                new.append(_density(C, filled))
            D = new
        return False

    def _finish(self, energy, D, F, steps):
        self.steps, self._D, self._F = steps, D, F
        self._energy = energy + float(self.nuclear_repulsion)
        self.energy = _shown(self._energy, 10)
        self._values, self._C = [], []
        for G in F:
            values, C = eigen(product(self._X, G, turned(self._X)))
            self._values.append(values)
            C = product(C, self._X)
            self._C.append([[-c for c in row] if max(row, key=lambda c: round(abs(c), 6)) < 0 else row for row in C])
        self.orbital_energies = [_shown(v, 7, 1) for v in self._values[0]]
        self.orbital_energies_down = [_shown(v, 7, 1) for v in self._values[-1]]

    @property
    def _total(self):
        """The density matrix of both spins."""
        return _plus(*self._D) if len(self._D) > 1 else [[2 * c for c in row] for row in self._D[0]]

    # ----- what comes out -----

    def ionization_energy(self):
        """The energy to take out the electron that is held the least, as if the others stayed as they are (Koopmans)."""
        top = max(values[filled - 1] for values, filled in zip(self._values, self._filled) if filled)
        return Quantity(_shown(-top, 7) * hartree_energy.value, "J").to("eV")

    def gap(self):
        """The energy between the highest orbital with an electron and the lowest empty one, in hartrees."""
        pairs = [(v[k - 1], v[k]) for v, k in zip(self._values, self._filled) if 0 < k < len(v)]
        if not pairs:
            raise ValueError("there is no empty orbital in this basis set")
        return _shown(min(b for _, b in pairs) - max(a for a, _ in pairs), 7)

    def kinetic_energy(self):
        """The energy of the motion of all electrons. By the virial theorem it's near to minus the whole energy at the best shape."""
        return _shown(trace(self._total, self.basis._simple()[1]), 9)

    def dipole_moment(self):
        """The dipole of the whole molecule as a vector, in debye. It points from minus to plus. Ions have it from the center of mass.

        >>> water = MolecularHartreeFock("water")
        >>> [round(c, 3) for c in water.dipole_moment()]                       # measured: 1.855
        [0, 0, 1.725]
        """
        return Vector(*[_shown(c, 8, 1) for c in self._dipole()])

    def _dipole(self):
        places, m = self.basis._places, [float(c) for c in self.molecule.masses]
        D, out = self._total, []
        for k in range(3):
            total = dot(self.basis._charges, [p[k] for p in places]) - trace(D, self.basis._simple()[3 + k])
            out.append((total - self.charge * dot(m, [p[k] for p in places]) / sum(m)) * DEBYE)
        return out

    def charges(self, method="mulliken"):
        """The charge of each atom, in elementary charges. The space between atoms has no owner, so this depends on the method and the basis set.

        Parameters
        ----------
        method : str, optional
            "mulliken" gives half of what two functions share to each, and "lowdin" first makes the functions orthogonal.

        Examples
        --------
        >>> [round(q, 3) for q in MolecularHartreeFock("water").charges()]
        [-0.365, 0.183, 0.183]
        """
        if method == "mulliken":
            each = [dot(a, b) for a, b in zip(self._total, self._S)]
        elif method == "lowdin":
            values, vectors = eigen(self._S)
            half = product(turned(vectors), [[floats.sqrt(v) * c for c in row] for v, row in zip(values, vectors)])
            each = [row[i] for i, row in enumerate(product(half, self._total, half))]
        else:
            raise ValueError('method must be "mulliken" or "lowdin"')
        return [_shown(z - sum(each[i] for s in self.basis._shells if s.atom == atom for i in range(s.first, s.first + s.functions)), 8, 1)
                for atom, z in enumerate(self.basis._charges)]

    def bond_order(self, i, j):
        """How many pairs of electrons two atoms share (Mayer, 1983): near 1 for a single bond and 3 for a triple one.

        >>> round(MolecularHartreeFock("HCN").bond_order(1, 2), 2)
        2.99
        """
        if i == j:
            raise ValueError("this needs two atoms")
        total = 0.0
        parts = [(self._total, 1.0)] + ([(_plus(*self._D, -1.0), 1.0)] if len(self._D) > 1 else [])
        rows = [[k for s in self.basis._shells if s.atom == atom for k in range(s.first, s.first + s.functions)] for atom in (i, j)]
        for D, factor in parts:
            PS = product(D, self._S)
            total += factor * sum(PS[a][b] * PS[b][a] for a in rows[0] for b in rows[1])
        return _shown(total, 8, 1)

    def spin_squared(self):
        """The mean of S^2, which is S*(S + 1) for a pure spin. With unrestricted orbitals it's a bit more."""
        if len(self._D) == 1:
            return Num(0)
        a, b = self._filled
        S = (a - b) / 2
        mixed = product(self._C[0][:a], self._S, turned(self._C[1][:b])) if b else []
        return _shown(S * (S + 1) + b - sum(c * c for row in mixed for c in row), 8, 1)

    def density(self, point):
        """How many electrons there are for each cubic Bohr radius, at a place in angstrom.

        >>> round(MolecularHartreeFock("water", "6-31G").density((0, 0, 0)), 1)
        291.2
        """
        return _shown(self._at(point, self._total), 8)

    def spin_density(self, point):
        """The same, only for spin up minus spin down."""
        return _shown(self._at(point, _plus(*self._D, -1.0)), 8) if len(self._D) > 1 else Num(0)

    def _at(self, point, D):
        v = integrals.values_at(self.basis._shells, [[float(c) * ANGSTROM for c in point]])[0]
        return dot(v, [dot(row, v) for row in D])

    def orbital(self, k, spin="up"):
        """The orbital number k = 0, 1, 2, ... from the lowest energy, as a function of a place in angstrom. The integral of its square in Bohr radii is 1."""
        if spin not in ("up", "down"):
            raise ValueError('spin must be "up" or "down"')
        C = self._C[0 if spin == "up" else -1]
        if _count_of(k, "k") >= len(C):
            raise ValueError(f"there are only {len(C)} orbitals")
        row, shells = C[k], self.basis._shells

        def psi(*point):
            point = point[0] if len(point) == 1 else point
            return _shown(dot(row, integrals.values_at(shells, [[float(c) * ANGSTROM for c in point]])[0]), 9)
        return psi

    def potential(self, point):
        """The electric potential at a place in angstrom, in hartrees for each elementary charge: of the nuclei and the cloud of the electrons.

        >>> water = MolecularHartreeFock("water")
        >>> round(water.potential((0, 0, 3)), 3), round(water.potential((0, 0, -3)), 3)        # at the hydrogens and behind the oxygen
        (0.021, -0.02)
        """
        at = [float(c) * ANGSTROM for c in point]
        total = trace(self._total, integrals.one_electron(self.basis._shells, [[*at, 1.0]])[2])
        for z, p in zip(self.basis._charges, self.basis._places):
            r = floats.dist(at, p)
            if r < 1e-9:
                raise ValueError("the potential is infinite at a nucleus")
            total += z / r
        return _shown(total, 8)

    def orbital_symmetries(self, count=None):
        """Which representation of the point group each orbital belongs to, from the lowest one on.

        Parameters
        ----------
        count : int, optional
            How many orbitals. Without it, all with electrons and the next one.

        Examples
        --------
        >>> MolecularHartreeFock("water").orbital_symmetries()
        ['A1', 'A1', 'B1', 'A1', 'B2', 'A1']
        """
        from .shapes import orbital_symmetries
        count = min(self._filled[0] + 1, len(self._C[0])) if count is None else min(_count_of(count, "count", 1), len(self._C[0]))
        return orbital_symmetries(self, count)

    # ----- forces, shapes and vibrations -----

    def _slopes(self):
        """How the energy changes with x, y and z of each atom, in hartrees for each Bohr radius."""
        basis = self.basis
        W = None
        for C, values, filled in zip(self._C, self._values, self._filled):
            part = product(turned([[v * c for c in row] for v, row in zip(values, C[:filled])]), C[:filled]) if filled else None
            W = part if W is None else W if part is None else _plus(W, part)
        D = self._D
        if len(D) == 1:
            W, D = [[2 * c for c in row] for row in W], [D[0], D[0]]
        charges = [[*p, z] for p, z in zip(basis._places, basis._charges)]
        out = integrals.slopes(basis._shells, charges, self._total, W, D, self._exchange)
        for i, (*p, y) in enumerate(charges):
            for j, (*q, z) in enumerate(charges[:i]):
                r = floats.dist(p, q)
                for k in range(3):
                    f = -y * z * (p[k] - q[k]) / r ** 3
                    out[i][k] += f
                    out[j][k] -= f
        return self._more_slopes(out)

    def _more_slopes(self, out):
        return out

    def forces(self):
        """The force on each atom as a list of vectors, in hartrees for each Bohr radius (82.387 nN).

        >>> stretched = MolecularHartreeFock([("H", 0, 0, 0), ("H", 0, 0, 1)])
        >>> [round(f[2], 4) for f in stretched.forces()]                       # they pull each other back
        [0.1486, -0.1486]
        """
        return [Vector(*[_shown(-c, 7, 1) for c in row]) for row in self._slopes()]

    def optimized(self, saddle=False, steps=100):
        """The same calculation at the shape with the lowest energy near this one.

        Parameters
        ----------
        saddle : bool, optional
            Look for a transition state instead: a shape where the energy is largest along one direction, and lowest along all others. Start near it.
        steps : int, optional
            How many shapes to try at most.

        Raises
        ------
        ArithmeticError
            If there is none after so many steps, for example because the molecule falls apart.

        Examples
        --------
        >>> best = MolecularHartreeFock("water", "3-21G").optimized()
        >>> round(best.molecule.distance(0, 1), 3), round(best.molecule.angle(1, 0, 2), 1)
        (0.967, 107.7)
        """
        from .shapes import optimized
        return optimized(self, saddle, _count_of(steps, "steps", 1))

    def vibrations(self):
        """How the molecule vibrates, from the forces when each atom is moved a bit. Call it at the best shape, as `optimized` gives it.

        Returns
        -------
        MolecularVibrations
            With the wave numbers, symmetries and also ``intensities`` in the infrared, in km/mol. A wave number below 0 stands for an imaginary one: the energy falls in this direction.

        Examples
        --------
        >>> modes = MolecularHartreeFock("water", "3-21G").optimized().vibrations()
        >>> [round(f) for f in modes.frequencies], modes.symmetries             # too high by about 10%, as always with this method
        ([1799, 3812, 3946], ['A1', 'A1', 'B1'])
        """
        from .shapes import vibrations
        return vibrations(self)


class MolecularHartreeFock(MeanField):
    """A molecule by the method of Hartree and Fock: the best orbitals when each electron only feels the mean of the others.

    Parameters
    ----------
    molecule : Molecule, str, list or GaussianBasis
        The atoms with their places in angstrom, or a name that `Molecule` knows.
    basis : str or dict, optional
        The functions that the orbitals are made of, as for `GaussianBasis`. "STO-3G" is small and rough, "6-31G*" is usual, and "cc-pVTZ" is good.
    charge : int, optional
        1 for a molecule that lost an electron.
    multiplicity : int, optional
        One more than the number of unpaired electrons: 1 (singlet), 2 (doublet), 3 (triplet). Without it, the lowest one that is possible, which is wrong for O2.
    unrestricted : bool, optional
        True gives electrons with spin up and down their own orbitals. That's always so if some are unpaired, and it helps when a bond breaks.
    start : list, optional
        For going on from another calculation, used inside.

    Raises
    ------
    ValueError
        If the multiplicity doesn't fit to the electrons, or an element isn't in the basis set.
    ArithmeticError
        If the orbitals don't settle down.

    See Also
    --------
    KohnSham : With correlation, by a density functional.
    MollerPlesset, ConfigurationInteraction : What the mean field misses.
    HartreeFock : One atom, without a basis set.

    Notes
    -----
    The energy (in hartrees of 27.2 eV, with nuclei that stand still) is above the exact one. It gets lower with a larger basis set, down to the limit of Hartree and Fock, which
    still misses about 1% because electrons avoid each other one by one. That part matters for the energy of bonds, which come out too weak. Shapes are good to about 0.02
    angstrom. The roots by Roothaan and Hall (1951), and Pople and Nesbet (1954) for two kinds of orbitals.

    Examples
    --------
    >>> water = MolecularHartreeFock("water", "6-31G*")
    >>> round(water.energy, 5), round(water.ionization_energy().value, 1)        # measured: 12.6 eV
    (-76.01048, 13.5)
    >>> oxygen = MolecularHartreeFock([("O", 0, 0, 0), ("O", 0, 0, 1.2075)], "6-31G*", multiplicity=3)
    >>> round(oxygen.energy, 4), round(oxygen.spin_squared(), 2)                 # 2 for two electrons with parallel spins
    (-149.6148, 2.03)
    """
