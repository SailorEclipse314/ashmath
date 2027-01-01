"""Electrons in molecules: one electron around two nuclei exactly, flat rings and chains by Huckel, and the orbitals of two equal atoms."""

from functools import lru_cache

from ..core import float_functions as floats
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _rounded
from ..quantum_mechanics.potentials import _float_eigenvalues, _to_tridiagonal, _tridiagonal_values
from ..quantum_mechanics.states import _neat
from ..operator_theory.finite_operators import _hermitian_eigen
from ..stochastic_processes.chances import _count_of, _positive_number
from ..atomic_physics.atoms import SYMBOLS

__all__ = ["HydrogenMoleculeIon", "HuckelMolecule", "DiatomicOrbitals"]


# ----- one electron and two nuclei -----

@lru_cache(maxsize=32)
def _laguerre(n, a):
    from ..calculus.quadrature import gauss_rule
    return [(float(x), float(w)) for x, w in zip(*gauss_rule("laguerre", n, a))]


def _values(H):
    """The eigenvalues of a symmetric matrix of floats. Small ones are faster without the C++ core, which finds them exactly."""
    return sorted(_tridiagonal_values(*_to_tridiagonal(H))) if len(H) < 24 else _float_eigenvalues(H)


class HydrogenMoleculeIon:
    """One electron and two nuclei that stand still, such as H2+, the simplest molecule. Its energies are exact.

    Parameters
    ----------
    distance : number
        The distance of the nuclei in Bohr radii.
    charges : (number, number), optional
        The charges of the nuclei.

    Raises
    ------
    ValueError
        If the distance or a charge isn't above 0.

    See Also
    --------
    HydrogenAtom : One nucleus.
    DiatomicOrbitals : More electrons.

    Notes
    -----
    In coordinates from ellipses around the two nuclei Schrodinger's equation falls apart into three equations for one coordinate each (Burrau, 1927). A state has the
    number m around the axis, and counts of the places where it is 0: ``inner`` between the nuclei and ``outer`` across the ellipses. With m = 0, 1, 2 it is called sigma, pi,
    delta. Energies are in hartrees, with about 10 digits.

    Examples
    --------
    >>> ion = HydrogenMoleculeIon(2)
    >>> ion.energy()                                                          # with the repulsion of the nuclei
    -0.6026342145
    >>> ion.energy(inner=1)                                                    # above -1/2, so this one doesn't hold
    -0.1675343922
    >>> best = HydrogenMoleculeIon.equilibrium()
    >>> best.distance, best.energy()
    (1.997193, -0.6026346191)
    """

    def __init__(self, distance, charges=(1, 1)):
        self.distance = _positive_number(distance, "the distance")
        self.charges = tuple(_positive_number(c, "a charge") for c in charges)
        if len(self.charges) != 2:
            raise ValueError("this needs two charges")

    def __repr__(self):
        return f"<one electron and two nuclei, {self.distance} apart>"

    def _across(self, p, m, inner):
        """The eigenvalue of the coordinate between the nuclei, from -1 to 1, by Legendre functions."""
        b = float(self.distance * (self.charges[1] - self.charges[0]))
        size = 24 + inner + int(1.5 * p)
        c = [floats.sqrt(((m + k + 1) ** 2 - m * m) / (4 * (m + k + 1) ** 2 - 1)) for k in range(size + 1)]        # eta between neighbors
        if b == 0:                                                              # only every other function takes part
            ks = list(range(inner % 2, size, 2))
            D = [(m + k) * (m + k + 1) - p * p * (c[k] ** 2 + (c[k - 1] ** 2 if k else 0.0)) for k in ks]
            O = [-p * p * c[k] * c[k + 1] for k in ks[:-1]]
            H = [[D[i] if i == j else O[min(i, j)] if abs(i - j) == 1 else 0.0 for j in range(len(ks))] for i in range(len(ks))]
            return _values(H)[inner // 2]
        H = [[0.0] * size for _ in range(size)]
        for k in range(size):
            H[k][k] = (m + k) * (m + k + 1) - p * p * (c[k] ** 2 + (c[k - 1] ** 2 if k else 0.0))
            if k + 1 < size:
                H[k][k + 1] = H[k + 1][k] = -b * c[k]
            if k + 2 < size:
                H[k][k + 2] = H[k + 2][k] = -p * p * c[k] * c[k + 1]
        return _values(H)[inner]

    def _outward(self, p, m, outer):
        """The eigenvalue of the coordinate from 1 to inf, with functions x^(m/2)*exp(-p*x)*(a polynomial) of x = xi - 1."""
        a, size = float(self.distance * (self.charges[0] + self.charges[1])), 20 + 4 * outer
        rule = _laguerre(size + 8, max(m - 1, 0))
        rows = []
        for t, w in rule:                                                       # t = 2*p*x
            L = [1.0, 1.0 + m - t]
            for k in range(1, size):
                L.append(((2 * k + 1 + m - t) * L[k] - (k + m) * L[k - 1]) / (k + 1))
            slopes = [0.0] + [(k * L[k] - (k + m) * L[k - 1]) / t for k in range(1, size)]
            rows.append((t, w, L[:size], slopes))
        norm = [1.0]
        for k in range(1, m + 1):
            norm[0] *= k
        for k in range(1, size):
            norm.append(norm[-1] * (k + m) / k)
        H = [[0.0] * size for _ in range(size)]
        for t, w, L, slopes in rows:
            x = t / (2 * p)
            # X = t^(m/2)*exp(-t/2)*L, and X' by x is 2p*t^(m/2 - 1)*exp(-t/2)*(t*L' + (m - t)/2*L)
            left = w * (t if m else 1.0)
            value = (p * p * (1 + x) ** 2 - a * (1 + x)) * left
            turn = m * m * w / (x * (x + 2)) * t if m else 0.0
            motion = w * x * (x + 2) * 4 * p * p * (1 / t if m else 1 / (t * t))
            d = [t * s + (m - t) / 2 * v for s, v in zip(slopes, L)]
            for i in range(size):
                u, v = motion * d[i], (value + turn) * L[i]
                row = H[i]
                for j in range(i + 1):
                    row[j] += u * d[j] + v * L[j]
        for i in range(size):
            for j in range(i + 1):
                H[i][j] /= floats.sqrt(norm[i] * norm[j])
                H[j][i] = H[i][j]
        return _values(H)[outer]

    def electronic_energy(self, m=0, inner=0, outer=0):
        """The energy of the electron alone, without the repulsion of the nuclei."""
        m, inner, outer = _count_of(m, "m"), _count_of(inner, "inner"), _count_of(outer, "outer")
        R, both = float(self.distance), float(self.charges[0] + self.charges[1])

        def gap(p):                                                             # both equations have the same constant
            return self._outward(p, m, outer) + self._across(p, m, inner)
        # p^2 = -R^2*E/2. The atom that the nuclei would make together is below all of it.
        high = R * both / 2 * 1.001 + 1e-3
        low, up = high, gap(high)
        while up > 0:
            before, low = low, low * 0.8
            up = gap(low)
            if low < 1e-3 * high:
                raise ArithmeticError("this state isn't held, or only very weakly")
            if up <= 0:
                high = before
        a, b, fa, fb = low, high, up, gap(high)
        for step in range(100):
            c = (a * fb - b * fa) / (fb - fa) if step % 3 != 2 else (a + b) / 2
            fc = gap(c)
            if abs(b - a) < 1e-13 * b or fc == 0:
                break
            if (fc > 0) == (fb > 0):
                b, fb, fa = c, fc, fa / 2 if step % 3 != 2 else fa
            else:
                a, fa, fb = c, fc, fb / 2 if step % 3 != 2 else fb
            if abs(b - a) < 1e-13 * b:
                break
        return _rounded(Num(-2 * c * c / (R * R)), 11)

    def energy(self, m=0, inner=0, outer=0):
        """The energy with the repulsion of the nuclei. Without quantum numbers, that of the lowest state."""
        return _rounded(self.electronic_energy(m, inner, outer) + self.charges[0] * self.charges[1] / self.distance, 10)

    @staticmethod
    def equilibrium(charges=(1, 1)):
        """The distance where the lowest energy has its minimum, as a HydrogenMoleculeIon."""
        def energy(R):
            return float(HydrogenMoleculeIon(Num(R), charges).energy())
        points = [0.5, 1.25, 2.0, 2.75, 3.5, 4.25, 5.0]
        values = [energy(R) for R in points]
        k = values.index(min(values))
        if k in (0, len(points) - 1):
            raise ArithmeticError("these nuclei don't hold together with one electron")
        before, here, after = values[k - 1:k + 2]
        second = (before - 2 * here + after) / 0.75 ** 2
        R, h = points[k] - (after - before) / 1.5 / second, 0.02
        for step in range(8):                                                   # Newton's method, with slopes from 4 points
            e = [energy(R + j * h) for j in (-2, -1, 1, 2)]
            move = (e[0] - 8 * e[1] + 8 * e[2] - e[3]) / (12 * h) / second
            second = (e[0] - e[1] - e[2] + e[3]) / (3 * h * h)
            R -= move
            if step and abs(move) < 1e-7:
                break
        return HydrogenMoleculeIon(_rounded(Num(R), 7), charges)


# ----- Huckel -----

_RINGS = {"ethylene": ("chain", 2), "butadiene": ("chain", 4), "hexatriene": ("chain", 6), "allyl": ("chain", 3), "cyclobutadiene": ("ring", 4),
          "cyclopropenyl": ("ring", 3), "cyclopentadienyl": ("ring", 5), "benzene": ("ring", 6), "cycloheptatrienyl": ("ring", 7), "cyclooctatetraene": ("ring", 8)}
_FUSED = {"naphthalene": (10, [(i, (i + 1) % 10) for i in range(10)] + [(0, 5)]),
          "azulene": (10, [(i, (i + 1) % 10) for i in range(10)] + [(0, 4)]),
          "anthracene": (14, [(i, (i + 1) % 14) for i in range(14)] + [(0, 9), (2, 7)])}


class HuckelMolecule:
    """The electrons that are shared by all atoms of a flat molecule with double bonds, by Huckel's method.

    Parameters
    ----------
    molecule : str, Graph or list
        A name such as "benzene", "butadiene" or "naphthalene", a `Graph` whose vertices are the atoms, or a list of pairs of atoms with a bond.
    electrons : int, optional
        How many electrons are shared. Without it, one for each atom.
    sites : dict, optional
        {atom: h} for atoms that aren't carbon, whose own energy is alpha + h*beta: about 0.5 for nitrogen, and 1 for oxygen.
    bonds : dict, optional
        {(atom, atom): k} for bonds that are weaker or stronger: k*beta.

    Raises
    ------
    ValueError
        If the name isn't known, or there are too many electrons.

    See Also
    --------
    HydrogenMoleculeIon : Without approximations.
    Graph : The adjacency matrix has the same eigenvalues.

    Notes
    -----
    Each atom gives one orbital. An electron has the energy alpha there, and hops to a neighbor with beta, which is below 0: about -2.5 eV. Energies are given as x in
    ``alpha + x*beta``, so a positive x holds the molecule together. A ring is specially stable (aromatic) with 4n + 2 electrons.

    Examples
    --------
    >>> benzene = HuckelMolecule("benzene")
    >>> benzene.energies, benzene.delocalization_energy()                      # in units of beta
    ([2, 1, 1, -1, -1, -2], 2)
    >>> benzene.bond_order(0, 1)
    0.66666666666667
    >>> round(HuckelMolecule("butadiene").gap(), 10)
    1.2360679775
    """

    def __init__(self, molecule, electrons=None, sites=None, bonds=None):
        names = None
        if isinstance(molecule, str):
            if molecule in _RINGS:
                shape, n = _RINGS[molecule]
                pairs = [(i, i + 1) for i in range(n - 1)] + ([(0, n - 1)] if shape == "ring" else [])
            elif molecule in _FUSED:
                n, pairs = _FUSED[molecule]
            else:
                raise ValueError(f"{molecule!r} isn't known. These are: {', '.join([*_RINGS, *_FUSED])}")
            names = list(range(n))
        else:
            edges = molecule.edges if not isinstance(molecule, (list, tuple)) else molecule
            pairs = [tuple(e)[:2] for e in (edges() if callable(edges) else edges)]
            names = []
            for pair in pairs:
                names += [v for v in pair if v not in names]
            try:
                names.sort()
            except TypeError:
                pass
        self.atoms, n = names, len(names)
        if not n:
            raise ValueError("there are no atoms")
        place = {v: i for i, v in enumerate(names)}
        self.electrons = n if electrons is None else _count_of(electrons, "electrons")
        if self.electrons > 2 * n:
            raise ValueError(f"only {2 * n} electrons fit")
        H = [[Num(0)] * n for _ in range(n)]
        for v, h in (sites or {}).items():
            H[place[v]][place[v]] = Num(h)
        for a, b in pairs:
            k = Num((bonds or {}).get((a, b), (bonds or {}).get((b, a), 1)))
            H[place[a]][place[b]] = H[place[b]][place[a]] = k
        self.matrix, self._place = Matrix(H), place
        self._pairs = [(place[a], place[b]) for a, b in pairs]
        found = sorted(((value.real, vector) for value, vector in _hermitian_eigen(self.matrix)), key=lambda p: -p[0])
        self.energies = [_rounded(value, 14, 1) for value, _ in found]
        self._vectors = [[c.real if isinstance(c, Num) else Num(c) for c in vector] for _, vector in found]
        self.occupations = self._fill()

    def _fill(self):
        """How many electrons each orbital has. Those with the same energy share."""
        left, out, k = self.electrons, [], 0
        while k < len(self.energies):
            same = [j for j in range(k, len(self.energies)) if abs(self.energies[j] - self.energies[k]) < Num("1e-10")]
            here = min(left, 2 * len(same))
            out += [Num(here) / len(same)] * len(same)
            left -= here
            k += len(same)
        return out

    def __repr__(self):
        return f"<{len(self.atoms)} atoms that share {self.electrons} electrons>"

    def orbital(self, k):
        """The orbital number k = 0, 1, 2, ... from the lowest energy, as a Vector with a number for each atom."""
        v = self._vectors[_count_of(k, "k")]
        first = next((c for c in v if abs(c) > Num("1e-10")), Num(1))
        return Vector([_neat(-c if first < 0 else c) for c in v])

    def total_energy(self):
        """The energy of all shared electrons, in units of beta, above alpha for each."""
        return _rounded(sum((n * e for n, e in zip(self.occupations, self.energies)), Num(0)), 13, 1)

    def delocalization_energy(self):
        """How much more that is than for pairs of atoms with a double bond each, which have 2."""
        return self.total_energy() - self.electrons

    def gap(self):
        """The energy from the highest orbital with electrons to the next one, in units of beta. 0 if one is only half full."""
        last = max((k for k, n in enumerate(self.occupations) if n), default=-1)
        if last < 0 or last + 1 == len(self.energies):
            raise ValueError("there is no gap without electrons or without empty orbitals")
        return Num(0) if self.occupations[last] < 2 else self.energies[last] - self.energies[last + 1]

    def charge(self, atom):
        """How many of the shared electrons are at an atom."""
        i = self._place[atom]
        return _rounded(sum((n * v[i] ** 2 for n, v in zip(self.occupations, self._vectors)), Num(0)), 14, 1)

    def bond_order(self, a, b):
        """How strong the second bond between two atoms is: 1 for a double bond, and 0 for none."""
        i, j = self._place[a], self._place[b]
        return _rounded(sum((n * v[i] * v[j] for n, v in zip(self.occupations, self._vectors)), Num(0)), 14, 1)

    def is_aromatic(self):
        """Is it one ring with 4n + 2 electrons?

        >>> HuckelMolecule("benzene").is_aromatic(), HuckelMolecule("cyclobutadiene").is_aromatic()
        (True, False)
        """
        ring = len(self._pairs) == len(self.atoms) and all(sum(1 for p in self._pairs if i in p) == 2 for i in range(len(self.atoms)))
        return ring and self.electrons % 4 == 2


# ----- two atoms of the second row -----

class DiatomicOrbitals:
    """Which orbitals the electrons of a molecule with two light atoms fill, and how strong and how magnetic that makes it.

    Parameters
    ----------
    molecule : str
        Such as "O2", "CO", "N2+" or "O2-", with atoms from H to Ne.

    Raises
    ------
    ValueError
        If it isn't a molecule with two atoms from H to Ne.

    See Also
    --------
    DiatomicMolecule : Its vibration and rotation.
    ElectronConfiguration : The same for one atom.

    Notes
    -----
    Two orbitals of the atoms make one with a lower energy, which holds the molecule together, and one with a higher energy (marked ``*``) which drives it apart. The
    order is ``1s 1s* 2s 2s* 2p(pi) 2p(sigma) 2p*(pi) 2p*(sigma)``, and sigma comes before pi from O2 on.

    Examples
    --------
    >>> oxygen = DiatomicOrbitals("O2")
    >>> oxygen.bond_order, oxygen.unpaired, oxygen.term               # two electrons are alone, so a magnet attracts liquid oxygen
    (2, 2, '3Sigma-g')
    >>> print(DiatomicOrbitals("N2"))
    (1 sigma g)2 (1 sigma u*)2 (2 sigma g)2 (2 sigma u*)2 (1 pi u)4 (3 sigma g)2
    >>> [DiatomicOrbitals(m).bond_order for m in ("H2+", "He2", "N2+", "CO")]
    [0.5, 0, 2.5, 3]
    """

    def __init__(self, molecule):
        import re
        found = re.fullmatch(r"([A-Z][a-z]?)(2|[A-Z][a-z]?)(?:(\d?)([+-]))?", molecule)
        pair = (found[1], found[1] if found[2] == "2" else found[2]) if found else ()
        if not found or any(s not in SYMBOLS[:10] for s in pair):
            raise ValueError("this needs two atoms from H to Ne, such as 'O2' or 'CO+'")
        self.name, self.same = molecule, pair[0] == pair[1]
        numbers = [SYMBOLS.index(s) + 1 for s in pair]
        self.charge = 0 if not found[4] else int(found[3] or 1) * (1 if found[4] == "+" else -1)
        self.electrons = sum(numbers) - self.charge
        if not 0 < self.electrons <= 20:
            raise ValueError("only 1 to 20 electrons fit into these orbitals")
        if not self.same and min(numbers) < 3:
            raise ValueError("hydrogen and helium with another atom don't make these orbitals")
        late = sum(numbers) >= 16 and self.same
        order = [("sigma", "g", 1), ("sigma", "u", -1), ("sigma", "g", 1), ("sigma", "u", -1)]
        order += [("sigma", "g", 1), ("pi", "u", 1)] if late else [("pi", "u", 1), ("sigma", "g", 1)]
        order += [("pi", "g", -1), ("sigma", "u", -1)]
        left, counts, self._filled = self.electrons, {}, []
        for kind, parity, sign in order:
            key = (kind, parity) if self.same else kind
            counts[key] = counts.get(key, 0) + 1
            room = 2 if kind == "sigma" else 4
            if left:
                here = min(left, room)
                label = f"{counts[key]} {kind}" + (f" {parity}" if self.same else "") + ("*" if sign < 0 else "")
                self._filled.append((label, kind, parity, sign, here, room))
                left -= here

    @property
    def orbitals(self):
        """The electrons of each orbital, from the lowest energy."""
        return {label: count for label, _, _, _, count, _ in self._filled}

    @property
    def bond_order(self):
        """Half of the electrons that hold it together minus those that drive it apart."""
        return Num(sum(sign * count for _, _, _, sign, count, _ in self._filled)) / 2

    @property
    def unpaired(self):
        """How many electrons are alone in an orbital. If there are any, a magnet attracts the molecule."""
        _, _, _, _, count, room = self._filled[-1]
        return min(count, room - count)

    @property
    def term(self):
        """The symbol of the lowest state, such as 1Sigma+g for closed shells."""
        _, kind, parity, _, count, room = self._filled[-1]
        g = "" if not self.same else ("g" if parity == "g" or count % 2 == 0 else "u")
        if count == room:
            return "1Sigma+" + g
        if kind == "sigma":
            return "2Sigma+" + g
        return ("3Sigma-" if count == 2 else "2Pi") + g

    def __str__(self):
        return " ".join(f"({label}){count}" for label, count in self.orbitals.items())

    def __repr__(self):
        return f"DiatomicOrbitals({self.name!r})"
