"""Nuclides with their masses, and the drop of liquid that explains them."""

import re

from ..core.num import Num
from ..measure_theory.integrating import _rounded
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from ..atomic_physics.atoms import NAMES, SYMBOLS
from .table import records
from .units import electron, mass_unit, shown

__all__ = ["Nuclide", "LiquidDrop"]

_SHORT = {"n": (0, 1), "neutron": (0, 1), "p": (1, 1), "proton": (1, 1), "d": (1, 2), "deuteron": (1, 2), "deuterium": (1, 2), "t": (1, 3), "triton": (1, 3),
          "tritium": (1, 3), "h": (2, 3), "helion": (2, 3), "alpha": (2, 4), "a": (2, 4)}
# What can leave the nucleus: (protons, neutrons)
_PARTS = {"alpha": (2, 2), "n": (0, 1), "2n": (0, 2), "3n": (0, 3), "4n": (0, 4), "p": (1, 0), "2p": (2, 0), "3p": (3, 0), "d": (1, 1), "t": (1, 2), "helion": (2, 1),
          "palpha": (3, 2)}
_TURNS = {"2beta-": (-2, 2), "2beta+": (2, -2), "beta-": (-1, 1), "beta+": (1, -1), "capture": (1, -1), "gamma": (0, 0)}


def _lost(mode):
    """(the change from beta decay, the part that flies away or None), each as (protons, neutrons)."""
    if isinstance(mode, str):
        for name, turn in _TURNS.items():
            rest = mode[len(name):]
            if mode.startswith(name) and (not rest or rest in _PARTS and name in ("beta-", "beta+")):
                return turn, _PARTS.get(rest)
        if mode in _PARTS:
            return (0, 0), _PARTS[mode]
        if "-" in mode and "fission" not in mode:                              # a whole nucleus such as C-14
            try:
                part = Nuclide(mode)
            except ValueError:
                part = None
            if part:
                return (0, 0), (part.Z, part.N)
    raise ValueError(f"{mode!r} isn't a decay such as alpha, beta-, beta+, capture, gamma, n, 2p, beta-n or C-14")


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
            found = [Nuclide(Z, A) for (Z, A, level), record in records().items() if A >= 16 and not level and record.measured]
        else:
            found = [Nuclide(x) for x in nuclides]
            if any(not x.measured for x in found):
                raise ValueError("these masses must be measured ones")
        if len(found) < 5:
            raise ValueError("five numbers need at least five nuclides")
        empty = LiquidDrop()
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
    LiquidDrop : The masses of nuclides that aren't in the table.
    NuclearReaction : Nuclides that hit each other.
    DecayChain : What becomes of it.

    Notes
    -----
    The numbers are those of NUBASE2020 (Kondev and others, Chinese Physics C 45, 030001, 2021), the table that physicists agreed on. It has 3558 nuclides and their two
    lowest isomers, which are called "m" (or "m1") and "n" (or "m2"). ``measured`` says if the mass was measured. If not, it's what the neighbors suggest, mostly right to
    0.5 MeV. Nuclides that aren't in the table get theirs from `LiquidDrop`, which can be wrong by several MeV.

    Examples
    --------
    >>> iron = Nuclide("Fe-56")
    >>> iron.Z, iron.N, iron.mass
    (26, 30, Quantity('55.934935537 u'))
    >>> f"{iron.binding_energy() / 56:.5}"
    '8.7904 MeV'
    >>> Nuclide("alpha") == Nuclide(2, 4) == Nuclide("4He")
    True
    >>> Nuclide("Cs-137").half_life, Nuclide("Cs-137").decays
    (Quantity('30.04 yr'), {'beta-': 1})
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
        return self._record is not None and self._record.measured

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
        """The energy that it takes to pull out one part: "n", "p", "2n", "2p", "d", "t", "helion", "alpha", or a nuclide such as "C-14".

        >>> f"{Nuclide('alpha').separation_energy('p'):.4}"
        '19.81 MeV'
        """
        turn, lost = _lost(part)
        if turn != (0, 0) or not lost:
            raise ValueError(f'{part!r} isn\'t a part such as "n", "2p" or "alpha"')
        return shown(-self._released(part), digits=10)

    def _released(self, mode):
        """The energy that is set free, in MeV."""
        turn, part = _lost(mode)
        out = self._excess() - self.after(mode)._excess()
        if part:
            z, n = part
            out -= sum(k * Nuclide(x)._excess() for k, x in ((z, "p"), (n, "n"))) if not z or not n else \
                Nuclide("alpha")._excess() + Nuclide("p")._excess() if part == (3, 2) else Nuclide(z, z + n)._excess()
        return out - 2 * (1 + (turn[0] == 2)) * electron() if "beta+" in mode else out

    def decay_energy(self, mode):
        """The energy that a decay sets free. Below 0 it can't happen. The modes are those of `Nuclide.decays`.

        >>> f"{Nuclide('H-3').decay_energy('beta-').to('keV'):.4}", f"{Nuclide('Tc-99m').decay_energy('gamma').to('keV'):.4}"
        ('18.59 keV', '142.7 keV')
        """
        return shown(self._released(mode), digits=10)

    def after(self, mode):
        """What is left after a decay, in its ground state.

        >>> Nuclide("U-238").after("alpha"), Nuclide("C-14").after("beta-"), Nuclide("Br-87").after("beta-n")
        (Nuclide('Th-234'), Nuclide('N-14'), Nuclide('Kr-86'))
        """
        turn, part = _lost(mode)
        z, n = (turn[k] + (part[k] if part else 0) for k in (0, 1))
        if self.Z < z or self.N < n or self.A <= z + n:
            raise ValueError(f"{self} doesn't have enough protons or neutrons for that")
        return Nuclide(self.Z - z, self.A - z - n)

    @property
    def half_life(self):
        """The time until half of it has decayed. None if that isn't known, or if it's stable.

        >>> Nuclide("U-238").half_life, Nuclide("Tc-99m").half_life, Nuclide("Pb-208").half_life
        (Quantity('4.463 Gyr'), Quantity('6.0066 h'), None)
        """
        found = self._record and re.fullmatch(r"([\d.]+)(\D+)", self._record.half_life)
        return Quantity(Num(found[1]), found[2]) if found else None

    @property
    def stable(self):
        """Whether it's in the table, and nobody has seen it decay.

        >>> [A for A in range(200, 212) if Nuclide(82, A).stable]
        [204, 206, 207, 208]
        """
        return self._record is not None and self._record.half_life == "stable"

    @property
    def decays(self):
        """The ways in which it decays, as ``{mode: fraction}``. A fraction is None if it isn't known, or if nobody has seen this way although it may happen.

        "beta+" also stands for the electrons that are captured, and "capture" is there if only that happens. "beta-n" is a beta decay after which a neutron leaves at once,
        "gamma" an isomer that falls to a lower state, and "C-14" a nucleus that is thrown out whole.

        >>> Nuclide("K-40").decays
        {'beta-': 0.8928, 'beta+': 0.1072}
        """
        found = self._record.decays if self._record else {}
        if "beta+" in found and self._released("beta+") < 0:                   # not enough energy for a positron
            return {"capture" if mode == "beta+" else mode: fraction for mode, fraction in found.items()}
        return found

    @property
    def spin_parity(self):
        """The spin and the parity as a text, in brackets if they aren't certain. None if they aren't known.

        >>> Nuclide("U-235").spin_parity, Nuclide("Pa-234m").spin_parity
        ('7/2-', '(0-)')
        """
        return self._record.spin if self._record and self._record.spin != "-" else None

    @property
    def abundance(self):
        """Which part of its element on Earth it is, or 0.

        >>> Nuclide("U-235").abundance
        0.007204
        """
        return self._record and self._record.abundance or Num(0)

    def activity(self, amount):
        """How many nuclei decay in a second.

        Parameters
        ----------
        amount : str or Quantity
            A mass or an amount in moles.

        Raises
        ------
        ValueError
            If the half-life isn't known.

        Examples
        --------
        One gram of radium was once called a curie, and the potassium in a person is about 140 g:

        >>> f"{Nuclide('Ra-226').activity('1 g').to('GBq'):.3}"
        '36.6 GBq'
        >>> f"{Nuclide('K-40').activity(Quantity('140 g') * Nuclide('K-40').abundance):.2}"
        '4300 Bq'
        """
        from ..constants import avogadro_constant
        from ..core.functions import ln
        half = self.half_life
        if half is None and not self.stable:
            raise ValueError(f"the half-life of {self} isn't known")
        amount = Quantity(amount) if isinstance(amount, str) else amount
        if not isinstance(amount, Quantity):
            raise ValueError('the amount needs a unit, such as "1 g" or "1 mol"')
        try:
            moles = Num(amount.to("mol").value)
        except ValueError:
            moles = Num(amount.to("g").value) / (self.A + self._excess() / mass_unit())
        return shown(0 if half is None else moles * avogadro_constant.value * ln(Num(2)) / half.to("s").value, "Bq")

    @staticmethod
    def known(element=None):
        """All nuclides in the table, without isomers.

        Parameters
        ----------
        element : str or int, optional
            Only those of one element: its name, symbol or number of protons.

        Returns
        -------
        list of Nuclide
            Sorted by protons and neutrons.

        Examples
        --------
        >>> [str(x) for x in Nuclide.known("tin") if x.stable][:4], len(Nuclide.known())
        (['Sn-112', 'Sn-114', 'Sn-115', 'Sn-116'], 3558)
        """
        Z = element if element is None or isinstance(element, int) else _element(str(element))
        return [Nuclide(z, A) for z, A, level in records() if not level and Z in (None, z)]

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


def _element(text):
    if text.lower() in NAMES:
        return NAMES.index(text.lower()) + 1
    if text.capitalize() in SYMBOLS:
        return SYMBOLS.index(text.capitalize()) + 1
    raise ValueError(f"there is no element {text!r}")


def _read(name):
    text = str(name).strip()
    if text in _SHORT or text.lower() in _SHORT and len(text) > 1:
        return (*_SHORT.get(text, _SHORT.get(text.lower())), "")
    found = re.fullmatch(r"([A-Za-z]+)[- ]?(\d+)(m[12]?|n)?", text)
    if found:
        element, A, level = found.groups()
    else:
        found = re.fullmatch(r"(\d+)(m[12]?|n)[- ]?([A-Z][a-z]*)", text) or re.fullmatch(r"(\d+)()[- ]?([A-Za-z]+)", text)
        if not found:
            raise ValueError(f"{name!r} isn't a nuclide like U-238")
        A, level, element = found.groups()
    return (*_checked(_element(element), int(A)), {"m1": "m", "m2": "n"}.get(level, level or ""))
