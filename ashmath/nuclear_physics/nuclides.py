"""Nuclides with their masses, and the drop of liquid that explains them."""

import re

from ..core.num import Num
from ..measure_theory.integrating import _rounded
from ..stochastic_processes.chances import _count_of, _positive_number
from ..atomic_physics.atoms import NAMES, SYMBOLS
from .table import records
from .units import electron, mass_unit, shown

__all__ = ["Nuclide", "LiquidDrop"]

_SHORT = {"n": (0, 1), "neutron": (0, 1), "p": (1, 1), "proton": (1, 1), "d": (1, 2), "deuteron": (1, 2), "deuterium": (1, 2), "t": (1, 3), "triton": (1, 3),
          "tritium": (1, 3), "h": (2, 3), "helion": (2, 3), "alpha": (2, 4), "a": (2, 4)}
# What leaves the nucleus: (protons, neutrons) that are lost
LOST = {"alpha": (2, 2), "beta-": (-1, 1), "beta+": (1, -1), "capture": (1, -1), "n": (0, 1), "2n": (0, 2), "p": (1, 0), "2p": (2, 0), "d": (1, 1), "t": (1, 2),
        "helion": (2, 1), "2beta-": (-2, 2), "gamma": (0, 0)}


class LiquidDrop:
    """The energy of a nucleus as if it were a charged drop of liquid, after Weizsaecker and Bethe (1935).

    Parameters
    ----------
    volume, surface, coulomb, asymmetry, pairing : number, optional
        The five numbers of the formula, in MeV. The ones here are common in textbooks.

    See Also
    --------
    Nuclide : With measured masses, where there are any.
    WoodsSaxonNucleus : Shells, which this leaves out.

    Notes
    -----
    The binding energy is ``volume*A - surface*A^(2/3) - coulomb*Z(Z - 1)/A^(1/3) - asymmetry*(N - Z)^2/A``, and then ``pairing/sqrt(A)`` more if Z and N are
    both even, or less if both are odd. It's usually right to 1 %. Close to the magic numbers nuclei are bound by up to 15 MeV more.

    Examples
    --------
    >>> drop = LiquidDrop()
    >>> f"{drop.binding_energy(26, 56) / 56:.4}"
    '8.846 MeV'
    >>> drop.most_stable(125), drop.most_stable(238)
    (53, 94)
    """

    def __init__(self, volume="15.75", surface="17.8", coulomb="0.711", asymmetry="23.7", pairing="11.18"):
        self.volume, self.surface, self.coulomb = (_positive_number(x, "each number", True) for x in (volume, surface, coulomb))
        self.asymmetry, self.pairing = (_positive_number(x, "each number", True) for x in (asymmetry, pairing))

    def __repr__(self):
        return f"LiquidDrop({self.volume}, {self.surface}, {self.coulomb}, {self.asymmetry}, {self.pairing})"

    def _parts(self, Z, A):
        """What each of the five numbers is multiplied with."""
        third = Num(A).root(3)
        even = (Z % 2 == 0) + ((A - Z) % 2 == 0) - 1
        return [Num(A), -third ** 2, -Num(Z * (Z - 1)) / third, -Num((A - 2 * Z) ** 2) / A, even / Num(A).sqrt()]

    def _binding(self, Z, A):
        return sum(a * b for a, b in zip((self.volume, self.surface, self.coulomb, self.asymmetry, self.pairing), self._parts(Z, A)))

    def binding_energy(self, Z, A):
        """The energy that it takes to pull a nucleus with Z protons and A nucleons apart."""
        return shown(self._binding(*_checked(Z, A)))

    def most_stable(self, A):
        """The number of protons with the lightest atom, where beta decay ends.

        >>> [LiquidDrop().most_stable(A) for A in (16, 56, 197)]
        [8, 26, 79]
        """
        A = _count_of(A, "A", 1)
        heavier = electron() + _PROTON() - _NEUTRON()
        return min(range(A + 1), key=lambda Z: heavier * Z - self._binding(Z, A))

    def fissility(self, Z, A):
        """Half of the Coulomb energy over the energy of the surface. Above 1 a ball falls apart by itself.

        >>> round(LiquidDrop().fissility(92, 236), 2)
        0.71
        """
        Z, A = _checked(Z, A)
        _, s, c, _, _ = self._parts(Z, A)
        return _rounded(self.coulomb * c / (2 * self.surface * s), 12)

    def deformation_energy(self, Z, A, beta):
        """How much more energy an ellipsoid has than a ball, for a small deformation beta.

        >>> drop = LiquidDrop()
        >>> f"{drop.deformation_energy(92, 236, 0.2):.3}", drop.deformation_energy(130, 300, 0.2).value < 0
        ('1.26 MeV', True)
        """
        from ..core.functions import pi
        Z, A = _checked(Z, A)
        _, s, c, _, _ = self._parts(Z, A)
        square = 5 * Num(beta) ** 2 / (4 * pi())
        return shown(square * (2 * self.surface * -s - self.coulomb * -c) / 5)

    @staticmethod
    def fit(nuclides=None):
        """The numbers that fit best to measured binding energies, by least squares.

        Parameters
        ----------
        nuclides : list of Nuclide or str, optional
            By default all that were measured and have at least 16 nucleons.

        Returns
        -------
        LiquidDrop
            With its five numbers.

        Raises
        ------
        ValueError
            If there are fewer than five.

        Examples
        --------
        >>> drop = LiquidDrop.fit()
        >>> 14 < drop.volume < 17
        True
        """
        from ..core.matrix import Matrix
        from ..core.vector import Vector
        from ..linear_algebra import least_squares
        if nuclides is None:
            found = [Nuclide(Z, A) for (Z, A, level) in records() if A >= 16 and not level]
        else:
            found = [Nuclide(x) for x in nuclides]
            if any(not x.measured for x in found):
                raise ValueError("these masses must be measured ones")
        if len(found) < 5:
            raise ValueError("five numbers need at least five nuclides")
        rows, empty = [], LiquidDrop()
        rows = [(empty._parts(x.Z, x.A), x._binding()) for x in found]
        A = Matrix([[sum(r[i] * r[j] for r, _ in rows) for j in range(5)] for i in range(5)])
        b = Vector([sum(r[i] * y for r, y in rows) for i in range(5)])
        made = LiquidDrop()
        made.volume, made.surface, made.coulomb, made.asymmetry, made.pairing = (_rounded(c, 12) for c in least_squares(A, b))
        return made


def _checked(Z, A):
    Z, A = _count_of(Z, "Z"), _count_of(A, "A", 1)
    if Z > A:
        raise ValueError("there can't be more protons than nucleons")
    return Z, A


def _PROTON():
    from ..constants import atomic_mass, proton_mass
    return proton_mass.value / atomic_mass.value * mass_unit()


def _NEUTRON():
    from ..constants import atomic_mass, neutron_mass
    return neutron_mass.value / atomic_mass.value * mass_unit()


class Nuclide:
    """A kind of nucleus: its mass, how strongly it's bound, and how it decays.

    Parameters
    ----------
    name : str, Nuclide or int
        Such as "U-238", "238U", "uranium-238", "Tc-99m" for an isomer, or "n", "p", "d", "t", "alpha". Or the number of protons, and then also A.
    A : int, optional
        The number of protons and neutrons, if the name is the number of protons.

    Raises
    ------
    ValueError
        If it can't be read.

    See Also
    --------
    LiquidDrop : Where masses come from that were never measured.
    NuclearReaction : Nuclides that hit each other.
    DecayChain : What becomes of it.

    Notes
    -----
    ``measured`` says if the mass is a measured one. Without one it's estimated with `LiquidDrop`, which can be wrong by several MeV.

    Examples
    --------
    >>> iron = Nuclide("Fe-56")
    >>> iron.Z, iron.N, iron.mass
    (26, 30, Quantity('55.934935537 u'))
    >>> f"{iron.binding_energy() / 56:.5}"
    '8.7904 MeV'
    >>> Nuclide("alpha") == Nuclide(2, 4) == Nuclide("4He")
    True
    """

    def __init__(self, name, A=None):
        self.level = ""
        if isinstance(name, Nuclide):
            self.Z, self.A, self.level = name.Z, name.A, name.level
        elif A is not None:
            self.Z, self.A = _checked(name, A)
        else:
            self.Z, self.A, self.level = _read(name)
        self._record = records().get((self.Z, self.A, self.level))
        if self.level and self._record is None:
            raise ValueError(f"the isomer {self} isn't in the table")

    @property
    def N(self):
        """The number of neutrons."""
        return self.A - self.Z

    @property
    def symbol(self):
        """The symbol of the element, such as "U"."""
        return _symbol(self.Z)

    @property
    def element(self):
        """The name of the element."""
        return "neutron" if not self.Z else NAMES[self.Z - 1] if self.Z <= len(NAMES) else f"element {self.Z}"

    @property
    def measured(self):
        """Whether its mass was measured, and not estimated."""
        return self._record is not None

    def _excess(self):
        """The mass of the atom less A mass units, in MeV."""
        if self._record:
            return self._record.excess
        return self.Z * records()[1, 1, ""].excess + self.N * records()[0, 1, ""].excess - LiquidDrop()._binding(self.Z, self.A)

    def _binding(self):
        light = records()[1, 1, ""].excess
        return self.Z * light + self.N * records()[0, 1, ""].excess - self._excess()

    def _bare(self):
        """The mass of the nucleus without electrons, in MeV. From lithium on, the energy that binds the electrons is an estimate (Lunney and others, 2003)."""
        Z = Num(self.Z)
        if self.Z <= 2:
            bound = (Num(0), Num("13.5984e-6"), Num("79.0052e-6"))[self.Z]     # measured
        else:
            bound = (Num("14.4381") * Z ** Num("2.39") + Num("1.55468e-6") * Z ** Num("5.35")) / 10 ** 6
        return self.A * mass_unit() + self._excess() - Z * electron() + bound

    @property
    def mass(self):
        """The mass of the neutral atom."""
        return shown(self.A + self._excess() / mass_unit(), "u", 14)

    @property
    def nuclear_mass(self):
        """The mass of the nucleus without its electrons.

        >>> f"{Nuclide('alpha').nuclear_mass:.7}"
        '4.001506 u'
        """
        return shown(self._bare() / mass_unit(), "u", 11)

    @property
    def mass_excess(self):
        """The mass of the atom less A atomic mass units, as an energy."""
        return shown(self._excess(), digits=10)

    def binding_energy(self):
        """The energy that it takes to pull it apart into protons and neutrons.

        >>> f"{Nuclide('d').binding_energy():.5}"
        '2.2246 MeV'
        """
        return shown(self._binding(), digits=10)

    def separation_energy(self, part="n"):
        """The energy that it takes to pull out one part: "n", "p", "2n", "2p", "d", "t", "helion" or "alpha".

        >>> f"{Nuclide('alpha').separation_energy('p'):.4}"
        '19.81 MeV'
        """
        if part not in LOST or min(LOST[part]) < 0 or part == "gamma":
            raise ValueError(f'{part!r} isn\'t a part such as "n", "2p" or "alpha"')
        return shown(-self._released(part), digits=10)

    def _released(self, mode):
        """The energy that is set free, in MeV."""
        rest = self.after(mode)
        z, n = LOST[mode]
        out = self._excess() - rest._excess()
        if mode == "beta+":
            return out - 2 * electron()
        if min(z, n) < 0 or mode == "gamma":
            return out
        count = 2 if mode[0] == "2" else 1
        return out - count * Nuclide(z // count, (z + n) // count)._excess()

    def decay_energy(self, mode):
        """The energy that a decay sets free: "alpha", "beta-", "beta+", "capture", "n", "p" and so on. Below 0 it can't happen.

        >>> f"{Nuclide('H-3').decay_energy('beta-').to('keV'):.4}"
        '18.59 keV'
        """
        if mode not in LOST:
            raise ValueError(f"{mode!r} isn't one of {', '.join(LOST)}")
        return shown(self._released(mode), digits=10)

    def after(self, mode):
        """What is left after a decay.

        >>> Nuclide("U-238").after("alpha"), Nuclide("C-14").after("beta-")
        (Nuclide('Th-234'), Nuclide('N-14'))
        """
        if mode not in LOST:
            raise ValueError(f"{mode!r} isn't one of {', '.join(LOST)}")
        z, n = LOST[mode]
        if self.Z < z or self.N < n or self.A <= z + n:
            raise ValueError(f"{self} doesn't have enough protons or neutrons for that")
        return Nuclide(self.Z - z, self.A - z - n)

    def radius(self):
        """About how large it is: 1.2 fm times the cube root of A.

        >>> f"{Nuclide('Pb-208').radius():.3}"
        '7.11 fm'
        """
        return shown(Num("1.2") * Num(self.A).root(3), "fm")

    def __eq__(self, other):
        return (self.Z, self.A, self.level) == (other.Z, other.A, other.level) if isinstance(other, Nuclide) else NotImplemented

    def __hash__(self):
        return hash((self.Z, self.A, self.level))

    def __str__(self):
        return "n" if (self.Z, self.A) == (0, 1) else f"{self.symbol}-{self.A}{self.level}"

    def __repr__(self):
        return f"Nuclide({str(self)!r})"


def _symbol(Z):
    return "n" if not Z else SYMBOLS[Z - 1] if Z <= len(SYMBOLS) else f"[{Z}]"


def _read(name):
    text = str(name).strip()
    if text in _SHORT or text.lower() in _SHORT and len(text) > 1:
        return (*_SHORT.get(text, _SHORT.get(text.lower())), "")
    found = re.fullmatch(r"([A-Za-z]+)[- ]?(\d+)(m?)", text)
    if found:
        element, A, level = found.groups()
    else:
        found = re.fullmatch(r"(\d+)(m?)[- ]?([A-Za-z]+)", text)
        if not found:
            raise ValueError(f"{name!r} isn't a nuclide like U-238")
        A, level, element = found.groups()
    if element.lower() in NAMES:
        Z = NAMES.index(element.lower()) + 1
    elif element.capitalize() in SYMBOLS:
        Z = SYMBOLS.index(element.capitalize()) + 1
    else:
        raise ValueError(f"there is no element {element!r}")
    return (*_checked(Z, int(A)), level)
