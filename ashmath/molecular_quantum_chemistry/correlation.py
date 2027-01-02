"""What the mean field misses: electrons get out of each other's way. Perturbation theory, and mixing many ways to fill the orbitals."""

from array import array

from ..constants import hartree_energy
from ..core import float_functions as floats
from ..core.num import Num
from ..core.vector import Vector
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of
from . import integrals
from .determinants import Space, _ones, strings
from .hartree_fock import DEBYE, MeanField, MolecularHartreeFock, _density, _plus, _shown
from .integrals import dot, eigen, product, trace, turned

__all__ = ["MollerPlesset", "ConfigurationInteraction"]


def _mean_field(given, options):
    return given if isinstance(given, MeanField) else MolecularHartreeFock(given, **options)


def _check_size(mean_field):
    if mean_field.basis.size > 120:
        raise ValueError(f"{mean_field.basis.size} functions are too many for this. Take a smaller basis set")


class MollerPlesset:
    """The energy of the correlation by perturbation theory of second order (MP2).

    Parameters
    ----------
    hartree_fock : MolecularHartreeFock, Molecule, str or list
        The mean field to start from, or the molecule.
    frozen : int, optional
        How many of the lowest orbitals stay as they are, such as 1 for water.
    **options
        For `MolecularHartreeFock`, if you give a molecule: basis, charge and so on.

    Raises
    ------
    ValueError
        If the orbitals are from a density functional, or there are too many functions.

    See Also
    --------
    ConfigurationInteraction : Without the assumption that the correlation is small.
    KohnSham : Correlation by the density.

    Notes
    -----
    Pairs of electrons jump together to empty orbitals. Each such jump lowers the energy by its strength squared, divided by what it costs (Moller and Plesset, 1934). That gives about
    80 to 90% of what the basis set can give, and it needs a good one, at least with d functions. It fails where bonds break. The energy can be below the exact one.

    Examples
    --------
    >>> mp2 = MollerPlesset("water", basis="6-31G*")
    >>> round(mp2.energy, 5), round(mp2.correlation_energy, 5)
    (-76.19905, -0.18857)
    """

    def __init__(self, hartree_fock, frozen=0, **options):
        h = self.hartree_fock = _mean_field(hartree_fock, options)
        if not isinstance(h, MolecularHartreeFock):
            raise ValueError("this needs orbitals of Hartree and Fock")
        _check_size(h)
        self.frozen = _count_of(frozen, "frozen")
        if self.frozen > h._filled[1]:
            raise ValueError("there are fewer orbitals with two electrons than that")
        V, n = h.basis._repulsion(), len(h._C[0])
        low = self.frozen

        def part(s, t):
            """The sum over pairs of one electron with each spin: (with the exchange, without it)"""
            a, b = h._filled[s], h._filled[t]
            s, t = min(s, len(h._C) - 1), min(t, len(h._C) - 1)
            if a <= low or b <= low or a == n and b == n:
                return 0.0, 0.0
            found, wide = array("d", integrals.orbital_integrals(V, h._C[s], h._C[t])), n * (n + 1) // 2
            e, f = h._values[s], h._values[t]
            direct = mixed = 0.0
            for i in range(low, a):
                # (i x|j y) for all x, j, y
                rows = {x: found[integrals._triangle(x, i) * wide:(integrals._triangle(x, i) + 1) * wide] for x in range(a, n)}
                for j in range(low, b):
                    K = [[rows[x][y * (y + 1) // 2 + j] for y in range(b, n)] for x in range(a, n)]
                    for x, row in enumerate(K):
                        cost = e[i] + f[j] - e[a + x]
                        for y, v in enumerate(row):
                            c = v / (cost - f[b + y])
                            direct += c * v
                            if s == t and a == b:
                                mixed += c * (v - K[y][x])
            return mixed, direct
        mixed, direct = part(0, 1)
        if len(h._C) == 1:
            same = mixed
        else:
            same = (part(0, 0)[0] + part(1, 1)[0]) / 2
        self.same_spin, self.opposite_spin = _shown(same, 9), _shown(direct, 9)
        self.correlation_energy = _shown(same + direct, 9)
        self.energy = _shown(h._energy + same + direct, 10)

    def __repr__(self):
        return f"<MP2 for {self.hartree_fock.molecule.formula} with {self.hartree_fock.basis.name}: {self.energy} hartrees>"

    def scaled(self, opposite="1.2", same="0.333333333333"):
        """The energy with other weights for the two kinds of pairs, as Grimme (2003) found them to be better.

        >>> round(MollerPlesset("water", basis="6-31G*").scaled(), 5)
        -76.19489
        """
        return _shown(float(self.hartree_fock.energy) + float(Num(opposite)) * float(self.opposite_spin) + float(Num(same)) * float(self.same_spin), 10)


class ConfigurationInteraction:
    """Mixes many ways to put the electrons into the orbitals. With all of them the energies are exact for the basis set, also of excited states.

    Parameters
    ----------
    mean_field : MolecularHartreeFock, KohnSham, Molecule, str or list
        What gives the orbitals, or the molecule.
    excitations : int, optional
        How many electrons at most are moved from the lowest orbitals: 1 for a first look at excited states, 2 (CISD) for the correlation. Without it, any number of them (full CI).
    states : int, optional
        How many states, from the lowest energy on.
    frozen : int, optional
        How many of the lowest orbitals always keep two electrons. Inner shells hardly matter for bonds, and without them it's much quicker.
    orbitals : int, optional
        How many of the orbitals after these take part. Without it, all.
    **options
        For `MolecularHartreeFock`, if you give a molecule: basis, charge and so on.

    Raises
    ------
    ValueError
        If there are more than a million ways, or too few for so many states.
    ArithmeticError
        If the states don't settle down.

    See Also
    --------
    MollerPlesset : Quicker, for when the correlation is small.
    MolecularHartreeFock : The orbitals.

    Notes
    -----
    Each way to fill the orbitals is a determinant, and the lowest eigenvalues of the energy between all of them are found step by step (Davidson, 1975). Their number grows very
    quickly: water has 441 in STO-3G and 1.6 million in 6-31G, or 245,025 with one frozen orbital, which takes about 20 seconds. Breaking bonds and excited states come out right, where a mean
    field fails. With only two moved electrons the energy of two molecules far apart isn't the sum of both. States have the spin along z of the mean field, so for a singlet the
    triplets are in the list too: ``spin_squared`` tells them apart.

    Examples
    --------
    >>> full = ConfigurationInteraction("water")
    >>> full.count, round(full.energy, 6), round(full.correlation_energy, 6)
    (441, -75.012759, -0.049639)
    >>> h2 = ConfigurationInteraction([("H", 0, 0, 0), ("H", 0, 0, 0.7414)], states=3, basis="6-31G**")
    >>> round(h2.energy, 5), [round(E.value, 2) for E in h2.excitation_energies()], round(h2.spin_squared(1), 6)       # exact: -1.17447
    (-1.16515, [10.92, 15.01], 2)
    """

    def __init__(self, mean_field, excitations=None, states=1, frozen=0, orbitals=None, **options):
        h = self.mean_field = _mean_field(mean_field, options)
        _check_size(h)
        self.frozen, states = _count_of(frozen, "frozen"), _count_of(states, "states", 1)
        if self.frozen > h._filled[1]:
            raise ValueError("there are fewer orbitals with two electrons than that")
        m = len(h._C[0]) - self.frozen
        m = m if orbitals is None else min(m, _count_of(orbitals, "orbitals", 1))
        a, b = (k - self.frozen for k in h._filled)
        if a > m:
            raise ValueError("the electrons need more orbitals")
        if m > 60:
            raise ValueError("this works with up to 60 orbitals")
        self.orbitals, self.excitations = m, a + b if excitations is None else _count_of(excitations, "excitations", 1)
        up, down = strings(m, a, self.excitations), strings(m, b, self.excitations)
        self.count = sum(len(x) * len(y) for i, x in enumerate(up) for j, y in enumerate(down) if i + j <= self.excitations)
        if self.count > 1_000_000:
            raise ValueError(f"there are {self.count} ways to fill the orbitals. Take a smaller basis set, frozen=, orbitals= or excitations=2")
        if states > self.count:
            raise ValueError(f"there are only {self.count} states")
        pairs = [(x, y) for i, xs in enumerate(up) for j, ys in enumerate(down) if i + j <= self.excitations for x in xs for y in ys]
        self._prepare(h, m)
        self._space = Space(pairs, m, self._lists)
        self._found = self._space.lowest(states)
        self._found = [(E, x if max(x, key=abs) > 0 else [-c for c in x]) for E, x in self._found]
        self.energies = [_shown(E + self._rest, 10) for E, _ in self._found]
        self.energy = self.energies[0]
        self.correlation_energy = _shown(self._found[0][0] - self._space.diagonal[0], 8)

    def _prepare(self, h, m):
        """The integrals between the orbitals that take part, in the field of the frozen ones."""
        C, low, V = [h._C[0], h._C[-1]], self.frozen, h.basis._repulsion()
        self._rest = float(h.nuclear_repulsion)
        fields = [h._h, h._h]
        if low:
            D = [_density(c, low) for c in C]
            (J, K), (L, M) = integrals.fields(V, D)
            J = _plus(J, L)
            fields = [_plus(_plus(h._h, J), x, -1.0) for x in (K, M)]
            self._rest += sum(trace(P, _plus(h._h, F)) for P, F in zip(D, fields)) / 2
        self._C = [c[low:low + m] for c in C]
        one = [integrals.to_bytes(product(c, F, turned(c))) for c, F in zip(self._C, fields)]
        two = [integrals.orbital_integrals(V, self._C[0], self._C[0])]
        if len(h._C) == 1:
            two *= 3
        else:
            two += [integrals.orbital_integrals(V, self._C[0], self._C[1]), integrals.orbital_integrals(V, self._C[1], self._C[1])]
        self._lists = one + two

    def __repr__(self):
        return f"<{self.count} determinants for {self.mean_field.molecule.formula} with {self.mean_field.basis.name}: {self.energy} hartrees>"

    def _state(self, k):
        if _count_of(k, "a state") >= len(self._found):
            raise ValueError(f"there are only {len(self._found)} states. Ask for more with states=")
        return self._found[k][1]

    def excitation_energies(self):
        """How far the other states are above the lowest one, in eV."""
        return [Quantity(_shown(E - self._found[0][0], 8, 1) * hartree_energy.value, "J").to("eV") for E, _ in self._found[1:]]

    def configurations(self, state=0, count=5):
        """The ways to fill the orbitals that matter most, as a list of (weight, text). In the text, 2 is an orbital with two electrons, u and d are single ones, and 0 is empty.

        >>> stretched = ConfigurationInteraction([("H", 0, 0, 0), ("H", 0, 0, 4)])
        >>> [(round(w, 3), text) for w, text in stretched.configurations()]                      # two that matter as much: the bond is broken
        [(0.504, '20'), (0.496, '02')]
        """
        x = self._state(state)
        best = sorted(range(self.count), key=lambda k: -abs(x[k]))[:_count_of(count, "count", 1)]
        out = []
        for k in best:
            if x[k] ** 2 > 1e-8:
                a, b = self._space.pairs[k]
                text = "".join("0ud2"[(a >> p & 1) + 2 * (b >> p & 1)] for p in range(self.orbitals))
                out.append((_shown(x[k] ** 2, 8, 1), "2" * self.frozen + text))
        return out

    def spin_squared(self, state=0):
        """The mean of S^2: 0 for a singlet, 0.75 for a doublet, 2 for a triplet."""
        if len(self.mean_field._C) > 1:
            raise ValueError("this needs a mean field with the same orbitals for both spins")
        S, up = (self.mean_field.multiplicity - 1) / 2, {}
        for (a, b), c in zip(self._space.pairs, self._state(state)):           # turn one spin from down to up
            if abs(c) < 1e-9:
                continue
            free = b & ~a
            while free:
                bit = free & -free
                free ^= bit
                sign = -1 if (_ones(a & (bit - 1)) + _ones(b & (bit - 1))) % 2 else 1
                key = a | bit, b ^ bit
                up[key] = up.get(key, 0.0) + sign * c
        return _shown(S * (S + 1) + sum(c * c for c in up.values()), 7, 1)

    def natural_occupations(self, state=0):
        """How many electrons are in each natural orbital, the eigenvalues of the density matrix. Far from 2 and 0 a mean field is a bad picture.

        >>> [round(n, 2) for n in ConfigurationInteraction([("H", 0, 0, 0), ("H", 0, 0, 4)]).natural_occupations()]
        [1.01, 0.99]
        """
        if len(self.mean_field._C) > 1:
            raise ValueError("this needs a mean field with the same orbitals for both spins")
        x = self._state(state)
        values, _ = eigen(_plus(*self._space.moved(x, x)))
        return [Num(2)] * self.frozen + [_shown(v, 7, 1) for v in values[::-1]]

    def _between(self, k, j):
        """x, y and z between two states, for the electrons that aren't frozen, in Bohr radii."""
        found, out = self._space.moved(self._state(k), self._state(j)), []
        for kind in (3, 4, 5):
            M = self.mean_field.basis._simple()[kind]
            out.append(sum(trace(P, product(c, M, turned(c))) for P, c in zip(found, self._C)))
        return out

    def dipole_moment(self, state=0):
        """The dipole in a state as a vector, in debye.

        >>> [round(c, 3) for c in ConfigurationInteraction("water", 2).dipole_moment()]
        [0, 0, 1.617]
        """
        basis, out = self.mean_field.basis, []
        places, masses = basis._places, [float(c) for c in self.mean_field.molecule.masses]
        D = _plus(*[_density(c, self.frozen) for c in (self.mean_field._C[0], self.mean_field._C[-1])])
        for k, value in enumerate(self._between(state, state)):
            total = dot(basis._charges, [p[k] for p in places]) - value - (trace(D, basis._simple()[3 + k]) if self.frozen else 0.0)
            out.append(_shown((total - self.mean_field.charge * dot(masses, [p[k] for p in places]) / sum(masses)) * DEBYE, 8, 1))
        return Vector(*out)

    def oscillator_strength(self, state):
        """How strongly light lifts the lowest state to another one. It's 0 if that isn't allowed.

        >>> h2 = ConfigurationInteraction([("H", 0, 0, 0), ("H", 0, 0, 0.7414)], states=3, basis="6-31G**")
        >>> [round(h2.oscillator_strength(k), 3) for k in (1, 2)]                # to a triplet: not allowed
        [0, 0.621]
        """
        E = self._found[_count_of(state, "a state")][0] - self._found[0][0] if state < len(self._found) else len(self._state(state))
        return _shown(2 / 3 * E * sum(c * c for c in self._between(0, state)), 7, 1)

    def davidson_correction(self):
        """About how much more energy moving four electrons would give: the correlation times the weight of all other determinants (Langhoff and Davidson, 1974)."""
        return _shown((1 - self._found[0][1][0] ** 2) * (self._found[0][0] - self._space.diagonal[0]), 7)
