"""Molecules with two atoms: vibration and rotation together, and Morse's potential."""

from ..constants import atomic_mass, planck_constant, reduced_planck_constant, speed_of_light
from ..core import float_functions as floats
from ..core.functions import exp, ln, pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from .molecules import MASSES

__all__ = ["DiatomicMolecule", "MorsePotential"]

# we, we*xe, Be, ae (in 1/cm), the distance (angstrom) and D0 (eV): Huber and Herzberg, 1979.
_KNOWN = {
    "H2": ("H", "H", "4401.213", "121.336", "60.8530", "3.0622", "0.74144", "4.47813"),
    "HD": ("H", "D", "3813.15", "91.65", "45.655", "1.986", "0.74142", "4.51381"),
    "D2": ("D", "D", "3115.50", "61.82", "30.4436", "1.0786", "0.74152", "4.55625"),
    "HF": ("H", "F", "4138.32", "89.88", "20.9557", "0.798", "0.916808", "5.869"),
    "HCl": ("H", "Cl", "2990.946", "52.8186", "10.59341", "0.30718", "1.274552", "4.4336"),
    "HBr": ("H", "Br", "2648.975", "45.2175", "8.464884", "0.23328", "1.414435", "3.758"),
    "HI": ("H", "I", "2309.014", "39.6435", "6.5108", "0.1689", "1.60916", "3.0541"),
    "N2": ("N", "N", "2358.57", "14.324", "1.998241", "0.017318", "1.097685", "9.7594"),
    "O2": ("O", "O", "1580.193", "11.981", "1.44563", "0.01593", "1.20752", "5.11564"),
    "F2": ("F", "F", "916.64", "11.236", "0.89019", "0.013847", "1.41193", "1.602"),
    "Cl2": ("Cl", "Cl", "559.72", "2.675", "0.24399", "0.00149", "1.9879", "2.47937"),
    "I2": ("I", "I", "214.502", "0.6147", "0.037372", "0.0001138", "2.6663", "1.54238"),
    "CO": ("C", "O", "2169.81358", "13.28831", "1.93128087", "0.01750441", "1.128323", "11.092"),
    "NO": ("N", "O", "1904.204", "14.075", "1.70488", "0.0171", "1.15077", "6.497")}


_WAVES = Num("8065.543937349212")                                               # 1 eV in 1/cm


def _joules(wave):
    return Num(wave) * 100 * planck_constant.value * speed_of_light.value


class DiatomicMolecule:
    """A molecule with two atoms: the levels of its vibration and rotation.

    Parameters
    ----------
    atoms : str or (str, str)
        One that is known, such as "CO" (``DiatomicMolecule.known()`` lists them), or two symbols with the constants.
    we, wexe : number, optional
        The wave number of the vibration and how much the steps shrink, both in 1/cm.
    Be, ae : number, optional
        The constant of the rotation at rest and how much it shrinks with each step of the vibration, both in 1/cm.
    De : number, optional
        The depth of the potential in 1/cm. Without it, from Morse's potential or the measured energy.

    Raises
    ------
    ValueError
        If the molecule isn't known and has no constants.

    See Also
    --------
    MorsePotential : A potential with this shape, and its wave functions.
    vibrational_spectrum : The lines in the infrared.
    Molecule : More atoms.

    Notes
    -----
    The level with the quantum numbers v and J is at ``we*(v + 1/2) - wexe*(v + 1/2)^2 + B*J(J + 1) - D*J^2*(J + 1)^2`` with ``B = Be - ae*(v + 1/2)``
    and Kratzer's ``D = 4*Be^3/we^2``, which says how the rotation pulls the atoms apart. That is good for the lower levels.

    Examples
    --------
    >>> co = DiatomicMolecule("CO")
    >>> co.energy(1) - co.energy(0), round(co.bond_length().value, 4)
    (2143.23696, 1.1283)
    >>> round(co.force_constant().value)                                       # the spring, in N/m
    1902
    """

    def __init__(self, atoms, we=None, wexe=0, Be=None, ae=0, De=None):
        D0 = None
        if we is None:
            if atoms not in _KNOWN:
                raise ValueError(f"{atoms!r} isn't known, so give its constants. DiatomicMolecule.known() lists those that are")
            a, b, we, wexe, Be, ae, _, D0 = _KNOWN[atoms]
            atoms = a, b
        self.atoms = tuple(atoms)
        if len(self.atoms) != 2 or any(s not in MASSES for s in self.atoms):
            raise ValueError("atoms must be two symbols, such as ('H', 'Cl')")
        self.we, self.wexe, self.ae = _positive_number(we, "we"), _real(wexe, "wexe"), _real(ae, "ae")
        self.Be = None if Be is None else _positive_number(Be, "Be")
        if De is not None:
            self.De = _positive_number(De, "De")
        elif D0 is not None:
            self.De = Num(D0) * _WAVES + self.we / 2 - self.wexe / 4
        else:
            self.De = self.we ** 2 / (4 * self.wexe) if self.wexe > 0 else None

    @staticmethod
    def known():
        """The molecules whose constants are built in."""
        return list(_KNOWN)

    def __repr__(self):
        a, b = self.atoms
        return f"<molecule {a + '2' if a == b else a + b}: {self.we} 1/cm>"

    @property
    def reduced_mass(self):
        """m1*m2/(m1 + m2), in atomic mass units."""
        a, b = (Num(MASSES[s]) for s in self.atoms)
        return a * b / (a + b)

    def energy(self, v, J=0):
        """The energy of a level above the bottom of the potential, in 1/cm."""
        v, J = _count_of(v, "v") + Num(1) / 2, _count_of(J, "J")
        out = self.we * v - self.wexe * v ** 2
        if J:
            if self.Be is None:
                raise ValueError("this needs Be")
            x = J * (J + 1)
            out += (self.Be - self.ae * v) * x - 4 * self.Be ** 3 / self.we ** 2 * x * x
        return out

    def rotational_constant(self, v=0):
        """B for a level of the vibration, in 1/cm."""
        if self.Be is None:
            raise ValueError("this needs Be")
        return self.Be - self.ae * (_count_of(v, "v") + Num(1) / 2)

    def bond_length(self):
        """The distance of the atoms at the bottom of the potential, from Be."""
        if self.Be is None:
            raise ValueError("this needs Be")
        moment = Num(planck_constant.value) / (8 * pi() ** 2 * speed_of_light.value * 100 * self.Be)
        return Quantity(sqrt(moment / (self.reduced_mass * atomic_mass.value)), "m").to("angstrom")

    def force_constant(self):
        """How stiff the bond is, as a spring, in N/m."""
        return Quantity((2 * pi() * speed_of_light.value * 100 * self.we) ** 2 * self.reduced_mass * atomic_mass.value, "N/m")

    def dissociation_energy(self):
        """The energy to take the molecule apart from its lowest level.

        >>> round(DiatomicMolecule("H2").dissociation_energy().value, 3)
        4.478
        """
        if self.De is None:
            raise ValueError("this needs De or wexe")
        return Quantity(_rounded((self.De - self.energy(0)) / _WAVES, 12), "eV")

    def morse(self):
        """Morse's potential with this depth, frequency and distance."""
        if self.De is None or self.Be is None:
            raise ValueError("this needs De or wexe, and Be")
        m = self.reduced_mass * atomic_mass.value
        width = 2 * pi() * speed_of_light.value * 100 * self.we * sqrt(m / (2 * _joules(self.De))) * Num("1e-10")
        return MorsePotential(self.De, width, self.bond_length().value, self.reduced_mass)

    def isotope(self, a, b):
        """The same molecule with other isotopes, such as isotope("D", "Cl"): the same potential with other masses.

        >>> DiatomicMolecule("HCl").isotope("D", "Cl").we                      # measured: 2145.2
        2145.11564
        """
        if any(s not in MASSES for s in (a, b)):
            raise ValueError("these masses aren't known")
        m = Num(MASSES[a]) * Num(MASSES[b]) / (Num(MASSES[a]) + Num(MASSES[b]))
        r = sqrt(self.reduced_mass / m)
        return DiatomicMolecule((a, b), _rounded(self.we * r, 9), _rounded(self.wexe * r ** 2, 9), None if self.Be is None else _rounded(self.Be * r ** 2, 9),
                                _rounded(self.ae * r ** 3, 9), self.De)


class MorsePotential:
    """The potential D*(1 - exp(-a*(r - r0)))^2 between two atoms, whose levels are known exactly.

    Parameters
    ----------
    depth : number
        D, the energy to take the atoms apart from the bottom, in 1/cm.
    width : number
        a, in 1/angstrom. A large one is a narrow potential.
    distance : number
        r0, where the bottom is, in angstrom.
    mass : number
        The reduced mass in atomic mass units.

    Raises
    ------
    ValueError
        If a number isn't above 0, or not even one level fits.

    See Also
    --------
    DiatomicMolecule.morse : For a molecule.
    franck_condon_factors : Overlaps of the wave functions of two of them.
    energy_levels : For other potentials.

    Examples
    --------
    >>> morse = DiatomicMolecule("H2").morse()
    >>> morse.count, [round(E, 1) for E in morse.levels(3)]
    (17, [2169, 6317.2, 10212.5])
    >>> round(morse.mean_distance(0), 4), round(morse.mean_distance(5), 4)           # it gets longer when it swings
    (0.7641, 1.044)
    """

    def __init__(self, depth, width, distance, mass):
        self.depth, self.width = _positive_number(depth, "depth"), _positive_number(width, "width")
        self.distance, self.mass = _positive_number(distance, "distance"), _positive_number(mass, "mass")
        size = Num(reduced_planck_constant.value) ** 2 / (2 * self.mass * atomic_mass.value) * Num("1e20")          # J angstrom^2
        self._unit = size / _joules(1)                                              # 1/cm angstrom^2
        self._shape = sqrt(self.depth / self._unit) / self.width                     # lambda in the formulas
        if self._shape <= Num(1) / 2:
            raise ValueError("this potential is too weak for a level")

    def __repr__(self):
        return f"<Morse potential with {self.count} levels>"

    def __call__(self, r):
        """The potential at a distance in angstrom, in 1/cm above the bottom."""
        return self.depth * (1 - exp(-self.width * (Num(r) - self.distance))) ** 2

    @property
    def count(self):
        """How many levels there are."""
        k = self._shape - Num(1) / 2
        whole = int(k)
        return whole if k == whole else whole + 1

    def energy(self, v):
        """The energy of the level v = 0, 1, 2, ... above the bottom, in 1/cm."""
        if _count_of(v, "v") >= self.count:
            raise ValueError(f"there are only {self.count} levels")
        k = self._shape - v - Num(1) / 2
        return _rounded(self.depth - self._unit * self.width ** 2 * k ** 2, 12)

    def levels(self, count=None):
        """The energies of all levels, or of the lowest ones."""
        return [self.energy(v) for v in range(self.count if count is None else min(count, self.count))]

    def _wave(self, v):
        """The wave function as a function of floats, in 1/sqrt(angstrom)."""
        self.energy(v)
        k, width, r0 = float(self._shape), float(self.width), float(self.distance)
        s = 2 * (k - v) - 1                                                     # 2*(lambda - v) - 1
        half = (floats.log(s) + floats.lgamma(v + 1) - floats.lgamma(2 * k - v) + floats.log(width)) / 2

        def psi(r):
            power = floats.log(2 * k) - width * (r - r0)
            if power > 8:
                return 0.0
            z = floats.exp(power)
            if z > 1400:
                return 0.0
            last, now = 0.0, 1.0                                               # the polynomial of Laguerre with the number s
            for n in range(v):
                last, now = now, ((2 * n + 1 + s - z) * now - (n + s) * last) / (n + 1)
            return now * floats.exp(half + s / 2 * power - z / 2)
        return psi

    def state(self, v):
        """The wave function of the distance, as a WaveFunction with r in angstrom."""
        from ..quantum_mechanics.waves import WaveFunction
        self.energy(v)
        k, width, r0 = self._shape, self.width, self.distance
        s = 2 * (k - v) - 1
        size = sqrt(s * width) * exp((_loggamma(Num(v + 1)) - _loggamma(2 * k - v)) / 2)

        def psi(r):
            z = 2 * k * exp(-width * (r - r0))
            last, now = Num(0), Num(1)
            for n in range(v):
                last, now = now, ((2 * n + 1 + s - z) * now - (n + s) * last) / (n + 1)
            return size * now * exp(s / 2 * ln(z) - z / 2)
        low, high = self._ends(v)
        return WaveFunction(psi, on=(low, high), breaks=[low + (high - low) * i / 8 for i in range(1, 8)])

    def _ends(self, v):
        """Where the wave function is large enough to count."""
        psi, r0, a = self._wave(v), float(self.distance), float(self.width)
        low, high = r0, r0
        while low > r0 - 3 / a and (abs(psi(low)) > 1e-16 or low > r0 - 0.3 / a):
            low -= 0.02 / a
        k = float(self._shape) - v - 0.5
        high = r0 + (floats.log(2 * float(self._shape)) + 45 / k) / a
        while abs(psi(high)) < 1e-16 and high > r0:
            high -= 0.1 / a
        return Num(round(max(low, 1e-6), 6)), Num(round(high, 6))

    def mean_distance(self, v):
        """The mean distance of the atoms in a level, in angstrom."""
        from ..spectroscopy.molecules import overlap_integral
        return _rounded(Num(overlap_integral(self, v, self, v, lambda r: r)), 9)


def _loggamma(x):
    from ..special.gamma_family import loggamma
    return loggamma(x)


