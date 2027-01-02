"""Basis sets: the Gaussian functions around each atom that orbitals are made of."""

from functools import lru_cache

from ..atomic_physics.atoms import SYMBOLS
from ..constants import bohr_radius
from ..core import float_functions as floats
from ..core.matrix import Matrix
from ..core.num import Num
from ..measure_theory.integrating import _rounded
from ..molecular_physics.molecules import Molecule
from ..stochastic_processes.chances import _count_of
from . import integrals
from .basis_data import DATA

__all__ = ["GaussianBasis"]

ANGSTROM = 1e-10 / float(bohr_radius.value)                                    # in Bohr radii
_SETS = {"STO-3G": ("STO-3G",), "3-21G": ("3-21G",), "6-31G": ("6-31G",), "6-31G*": ("6-31G", "*"), "6-31G**": ("6-31G", "*", "**"), "6-311G**": ("6-311G**",),
         "cc-pVDZ": ("cc-pVDZ",), "aug-cc-pVDZ": ("cc-pVDZ", "aug"), "cc-pVTZ": ("cc-pVTZ",)}
_ALSO = {"6-31G(d)": "6-31G*", "6-31G(d,p)": "6-31G**", "6-311G(d,p)": "6-311G**"}
_NAMES = {(1, 0, 0): "x", (0, 1, 0): "y", (0, 0, 1): "z"}


def nuclear_charge(symbol):
    return 1 if symbol in ("D", "T") else SYMBOLS.index(symbol) + 1


def _odd(n):
    """1*3*5*...*(n - 1), which is in the integral of x^n*exp(-x^2/2)."""
    return 0 if n % 2 else floats.prod(range(1, n, 2)) if n else 1


@lru_cache(maxsize=None)
def _solid(l):
    """r^l times the real spherical harmonics for m = -l ... l (x, y, z for l = 1), as rows of factors for the powers of x, y and z."""
    powers = integrals.powers_of(l)
    place = {p: k for k, p in enumerate(powers)}
    if l < 2:
        return [[float(i == j) for j in range(len(powers))] for i in range(len(powers))]
    out = []
    for m in range(-l, l + 1):
        row, k = [0.0] * len(powers), abs(m)
        # The slopes of (1 - z^2)^l give Legendre's functions, and (x + iy)^k the turns around z.
        for j in range((l - k) // 2 + 1):
            c = (-1) ** j * floats.comb(l, j) * floats.comb(2 * l - 2 * j, l) * floats.factorial(l - 2 * j) / floats.factorial(l - 2 * j - k)
            for p in range(j + 1):                                              # r^(2j) = the sum of x^(2s)*y^(2t)*z^(2(j - s - t))
                for s in range(p + 1):
                    d = c * floats.comb(j, p) * floats.comb(p, s)
                    for q in range(k + 1):                                      # (x + iy)^k
                        if q % 2 != (m < 0):
                            continue
                        sign = (-1) ** (q // 2)
                        row[place[2 * s + k - q, 2 * (p - s) + q, 2 * (j - p) + l - 2 * j - k]] += sign * d * floats.comb(k, q)
        out.append(row)
    return out


@lru_cache(maxsize=None)
def _mix(l, round_):
    """The functions of a shell, each with the same size."""
    powers, out = integrals.powers_of(l), []
    for row in _solid(l) if round_ else [[float(i == j) for j in range(len(powers))] for i in range(len(powers))]:
        size = sum(a * b * floats.prod(_odd(x + y) for x, y in zip(p, q)) for a, p in zip(row, powers) for b, q in zip(row, powers))
        out.append([c / floats.sqrt(size) for c in row])
    return out


def _shell(l, atom, at, a, c, round_):
    """A shell whose functions have the norm 1. The factors c are for functions that have it alone."""
    c = [x * (2 * e / floats.pi) ** 0.75 * (4 * e) ** (l / 2) for e, x in zip(a, c)]
    size = sum(x * y * (floats.pi / (e + f)) ** 1.5 / (2 * (e + f)) ** l for e, x in zip(a, c) for f, y in zip(a, c))
    return integrals.Shell(l, atom, list(at), list(a), [x / floats.sqrt(size) for x in c], _mix(l, round_))


def _read(text):
    """[(l, exponents, factors)] of the shells in a text."""
    out = []
    for part in text.split("; "):
        letters, rest = part.split(" ", 1)
        a, *columns = [[float(x) for x in column.split()] for column in rest.split("|")]
        for k, column in enumerate(columns):
            l = "spdfg".index(letters[k] if len(letters) > 1 else letters)
            out.append((l, [e for e, c in zip(a, column) if c], [c for c in column if c]))
    return out


class GaussianBasis:
    """Gaussian functions around the atoms of a molecule, and the integrals over them.

    Parameters
    ----------
    molecule : Molecule, str or list
        The atoms, or what `Molecule` takes.
    basis : str or dict, optional
        "STO-3G", "3-21G", "6-31G", "6-31G*", "6-31G**", "6-311G**", "cc-pVDZ", "aug-cc-pVDZ" or "cc-pVTZ", which are built in for hydrogen to argon.
        Or your own: {"H": [("s", [1.3, 0.2], [0.4, 0.7]), ...]} with the letter, the exponents in 1/bohr^2, and the factors of functions of norm 1.

    Raises
    ------
    ValueError
        If the set or an element in it isn't known.

    See Also
    --------
    MolecularHartreeFock : The best orbitals made of these.
    KohnSham : The same with a density functional.

    Notes
    -----
    A function is ``x^i*y^j*z^k`` times a sum of bells ``exp(-a*r^2)``. Real orbitals fall off like ``exp(-a*r)``, but integrals over bells are simple, and a few bells come
    near to them. STO-3G has just one function for each orbital of the atom. 6-31G has two for the outer ones, a star adds the next shape (d), and in cc-pVDZ and
    cc-pVTZ the sets get better in steps. Lengths are in Bohr radii and energies in hartrees here. Functions of one shell with l = 2 and more go from m = -l to l,
    only 6-31G* and 6-31G** have all six products of x, y and z, as when they were made.

    Examples
    --------
    >>> basis = GaussianBasis("water", "6-31G*")
    >>> basis.size, basis.labels()[:5]
    (19, ['O 1s', 'O 2s', 'O 3s', 'O 2px', 'O 2py'])
    >>> hydrogen = GaussianBasis([("H", 0, 0, 0)], {"H": [("s", [0.5], [1])]})
    >>> round(hydrogen.kinetic()[0, 0], 10), round(hydrogen.repulsion(0, 0, 0, 0), 10)
    (0.75, 0.7978845608)
    """

    def __init__(self, molecule, basis="STO-3G"):
        self.molecule = molecule if isinstance(molecule, Molecule) else Molecule(molecule)
        self._places = [[c * ANGSTROM for c in p] for p in self.molecule.places]
        self._charges = [nuclear_charge(s) for s in self.molecule.symbols]
        self._given = basis
        if isinstance(basis, str):
            names = {n.lower(): n for n in (*_SETS, *_ALSO)}
            if basis.lower() not in names:
                raise ValueError(f"the basis set {basis!r} isn't known. These are: {', '.join(_SETS)}")
            self.name = _ALSO.get(names[basis.lower()], names[basis.lower()])
        else:
            self.name = "its own"
        self._shells, self._labels, first = [], [], 0
        for atom, (symbol, at) in enumerate(zip(self.molecule.symbols, self._places)):
            counts = {}
            for l, a, c in self._of_element(symbol):
                shell = _shell(l, atom, at, a, c, self.name not in ("6-31G*", "6-31G**"))
                shell.first = first
                first += shell.functions
                counts[l] = counts.get(l, l) + 1
                self._shells.append(shell)
                self._labels += [f"{symbol} {counts[l]}{'spdfg'[l]}{tail}" for tail in self._tails(l, shell.functions)]
        self.size = first
        self._kept = self._one = None

    def _of_element(self, symbol):
        element = "H" if symbol in ("D", "T") else symbol
        if self.name == "its own":
            if symbol not in self._given and element not in self._given:
                raise ValueError(f"the basis has nothing for {symbol}")
            out = []
            for letter, a, c in self._given.get(symbol, self._given.get(element)):
                a, c = [float(x) for x in a], [float(x) for x in c]
                if letter not in tuple("spdfg") or len(a) != len(c) or not a or min(a) <= 0:
                    raise ValueError('a shell is a letter of "spdfg", exponents above 0, and as many factors')
                out.append(("spdfg".index(letter), a, c))
            return out
        parts = [DATA[part].get(element) for part in _SETS[self.name]]
        if parts[0] is None:
            raise ValueError(f"{self.name} is only built in for hydrogen to argon, without {symbol}. You can give your own functions")
        return sorted([shell for part in parts if part for shell in _read(part)], key=lambda s: s[0])

    @staticmethod
    def _tails(l, count):
        if l == 0:
            return [""]
        if l == 1:
            return ["x", "y", "z"]
        if count != 2 * l + 1:
            return ["".join(c * n for c, n in zip("xyz", p)) for p in integrals.powers_of(l)]
        return [f"{m:+d}" if m else "0" for m in range(-l, l + 1)]

    @staticmethod
    def known():
        """The names of the sets that are built in."""
        return list(_SETS)

    def __repr__(self):
        return f"<{self.size} functions of {self.name} for {self.molecule.formula}>"

    def _moved(self, molecule):
        """The same functions around atoms at other places."""
        return GaussianBasis(molecule, self._given)

    def labels(self):
        """What each function is, such as "O 2px"."""
        return list(self._labels)

    def _simple(self):
        if self._one is None:
            self._one = integrals.one_electron(self._shells, [[*p, z] for p, z in zip(self._places, self._charges)])
        return self._one

    def _repulsion(self):
        if self._kept is None:
            if self.size > 200:
                raise ValueError(f"{self.size} functions are too many: there would be {self.size ** 4 // 8} integrals. Take a smaller basis set")
            self._kept = integrals.repulsion(self._shells)
        return self._kept

    def _matrix(self, k):
        return Matrix([[_rounded(Num(c), 13, 1) for c in row] for row in self._simple()[k]])

    def overlap(self):
        """The integrals of the products of two functions, as a matrix."""
        return self._matrix(0)

    def kinetic(self):
        """The energy of motion between two functions, in hartrees."""
        return self._matrix(1)

    def attraction(self):
        """The attraction by all nuclei between two functions, in hartrees."""
        return self._matrix(2)

    def dipole(self):
        """The integrals of x, y and z between two functions, as three matrices, in Bohr radii."""
        return [self._matrix(k) for k in (3, 4, 5)]

    def repulsion(self, i, j, k, l):
        """(ij|kl): how the charge f_i*f_j repels the charge f_k*f_l, in hartrees."""
        for c in (i, j, k, l):
            if _count_of(c, "a function") >= self.size:
                raise ValueError(f"there are only {self.size} functions")
        from array import array
        place = integrals._triangle(integrals._triangle(i, j), integrals._triangle(k, l))
        return _rounded(Num(array("d", self._repulsion()[8 * place:8 * place + 8])[0]), 12, 1)

    def values(self, point):
        """The values of all functions at a place in angstrom.

        >>> [round(v, 4) for v in GaussianBasis([("H", 0, 0, 0)]).values((0, 0, 0))]
        [0.6282]
        """
        return [Num(v) for v in integrals.values_at(self._shells, [[float(c) * ANGSTROM for c in point]])[0]]
