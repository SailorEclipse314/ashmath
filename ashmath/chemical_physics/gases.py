"""Molecules in a gas: their energy, entropy and heat capacity from the shape and the vibrations, and with them equilibria and rates."""

from ..constants import atomic_mass, boltzmann_constant, gas_constant, planck_constant
from ..core import float_functions as floats
from ..core.functions import exp, ln, pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_physics.molecules import Molecule, MolecularVibrations
from ..molecular_physics.rotation import kelvin, second_radiation
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from .rates import eckart_tunneling, hartrees_to_joules, joules_per_mole, kilojoules, wigner_tunneling

__all__ = ["MolecularGas", "equilibrium_constant", "TransitionStateRate", "RRKMRate"]

BAR = 100000


class MolecularGas:
    """A gas of molecules that don't see each other: everything that heat does to it, from how they move, turn and vibrate.

    Parameters
    ----------
    molecule : Molecule, str, list or a calculation
        The shape. Or a `MolecularHartreeFock` or `KohnSham` at its best shape, which also gives the vibrations, the energy and the multiplicity.
    frequencies : list or MolecularVibrations, optional
        The wave numbers of the vibrations in 1/cm. Those below 0 (imaginary ones, of a transition state) are left out.
    energy : number or Quantity, optional
        The energy at rest at this shape, in hartrees, for comparing different molecules.
    multiplicity : int, optional
        How many states the electrons have: 3 for O2.
    scale : number, optional
        What to multiply the wave numbers with. Those of Hartree and Fock are about 10% too high, so 0.89 helps.

    Raises
    ------
    ValueError
        If the number of vibrations doesn't fit to the molecule.

    See Also
    --------
    equilibrium_constant, TransitionStateRate : What to do with several of them.
    StatisticalSystem : Any levels.

    Notes
    -----
    The states are those of a box, a stiff rotor at high temperature, and springs. At 298.15 K and 1 bar that gives the entropy of small molecules to about 0.1%. Hydrogen and
    very cold gases need the exact levels of the rotor. All values are for one mole.

    Examples
    --------
    >>> water = MolecularGas("water", [1595, 3657, 3756])
    >>> round(water.entropy(298.15).value, 1), round(water.heat_capacity(298.15).value, 1)        # measured: 188.8 and 33.6 J/(mol K)
    (188.7, 33.5)
    >>> round(MolecularGas([("Ar", 0, 0, 0)]).entropy(298.15).value, 2)                            # measured: 154.85
    154.85
    """

    def __init__(self, molecule, frequencies=None, energy=None, multiplicity=None, scale=1):
        if hasattr(molecule, "vibrations") and hasattr(molecule, "forces"):       # a calculation
            frequencies = molecule.vibrations() if frequencies is None and len(molecule.molecule.symbols) > 1 else frequencies
            energy = molecule.energy if energy is None else energy
            multiplicity = molecule.multiplicity if multiplicity is None else multiplicity
            molecule = molecule.molecule
        self.molecule = molecule if isinstance(molecule, Molecule) else Molecule(molecule)
        if isinstance(frequencies, MolecularVibrations):
            frequencies = frequencies.frequencies
        scale = _positive_number(scale, "scale")
        waves = [_real(f, "a wave number") * scale for f in frequencies or []]
        self.frequencies, self.imaginary = [f for f in waves if f > 0], [-f for f in waves if f < 0]
        n = len(self.molecule.symbols)
        expected = 0 if n == 1 else 3 * n - (5 if self.molecule.is_linear() else 6)
        if len(waves) != expected:
            raise ValueError(f"this molecule has {expected} vibrations, not {len(waves)}")
        self._energy = Num(0) if energy is None else joules_per_mole(energy) if isinstance(energy, Quantity) else _real(energy, "energy") * hartrees_to_joules()
        self.multiplicity = 1 if multiplicity is None else _count_of(multiplicity, "multiplicity", 1)
        self._turning = [] if n == 1 else [c.value for c in self.molecule.rotational_constants("1/cm")]
        self._same = 1 if n == 1 else self.molecule.point_group.rotations

    def __repr__(self):
        return f"<gas of {self.molecule.formula}>"

    def _parts(self, T, pressure):
        """[(ln of the partition function, energy/(R*T), heat capacity/R)] for moving, turning, vibrating and the electrons."""
        m, k, h = self.molecule.mass * atomic_mass.value, Num(boltzmann_constant.value), Num(planck_constant.value)
        half = Num(1) / 2
        moving = ln((2 * pi() * m * k * T / h ** 2) ** (3 * half) * k * T / (pressure * BAR)), 3 * half, 3 * half
        turning = Num(0), Num(0), Num(0)
        if len(self._turning) == 1:
            turning = ln(T / (second_radiation() * self._turning[0] * self._same)), Num(1), Num(1)
        elif self._turning:
            a, b, c = self._turning
            turning = ln(sqrt(pi() * (T / second_radiation()) ** 3 / (a * b * c)) / self._same), 3 * half, 3 * half
        q = e = c = Num(0)
        for w in self.frequencies:
            x = second_radiation() * w / T
            small = exp(-x)
            q -= ln(1 - small)
            e += x * small / (1 - small)
            c += x * x * small / (1 - small) ** 2
        return [moving, turning, (q, e, c), (ln(Num(self.multiplicity)), Num(0), Num(0))]

    def partition_function(self, temperature, pressure=1):
        """The number of states that a molecule can reach in its part of the volume, counted from its lowest level. The pressure is in bar."""
        T = kelvin(temperature)
        return _rounded(exp(sum(p[0] for p in self._parts(T, _positive_number(pressure, "pressure")))), 12)

    def zero_point_energy(self):
        """Half a quantum for each vibration, in kJ/mol."""
        return kilojoules(self._zero())

    def _zero(self):
        return sum(self.frequencies, Num(0)) / 2 * second_radiation() * gas_constant.value

    def energy(self, temperature=0):
        """The inner energy, from the given energy on, with the vibrations at the absolute zero, in kJ/mol."""
        if not temperature:
            return kilojoules(self._energy + self._zero())
        T = kelvin(temperature)
        return kilojoules(self._energy + self._zero() + gas_constant.value * T * sum(p[1] for p in self._parts(T, Num(1))))

    def _enthalpy(self, T):
        return self._energy + self._zero() + gas_constant.value * T * (1 + sum(p[1] for p in self._parts(T, Num(1))))

    def enthalpy(self, temperature):
        """The energy and the work to make room for the gas, in kJ/mol."""
        return kilojoules(self._enthalpy(kelvin(temperature)), 15)

    def _entropy(self, T, pressure):
        return gas_constant.value * (1 + sum(p[0] + p[1] for p in self._parts(T, pressure)))

    def entropy(self, temperature, pressure=1):
        """In J/(mol K). The pressure is in bar."""
        return Quantity(_rounded(self._entropy(kelvin(temperature), _positive_number(pressure, "pressure")), 10), "J/(mol K)")

    def gibbs_energy(self, temperature, pressure=1):
        """The enthalpy minus the temperature times the entropy, in kJ/mol. At a fixed temperature and pressure it gets as low as it can."""
        T = kelvin(temperature)
        return kilojoules(self._gibbs(T, _positive_number(pressure, "pressure")), 15)

    def _gibbs(self, T, pressure):
        return self._enthalpy(T) - T * self._entropy(T, pressure)

    def heat_capacity(self, temperature):
        """At constant pressure, in J/(mol K)."""
        return Quantity(_rounded(gas_constant.value * (1 + sum(p[2] for p in self._parts(kelvin(temperature), Num(1)))), 10), "J/(mol K)")


def _sides(given):
    """[(gas, how many)] from one gas, a list, or a dict."""
    if isinstance(given, MolecularGas):
        return [(given, 1)]
    items = given.items() if isinstance(given, dict) else [(g, 1) for g in given]
    out = [(g, _positive_number(n, "how many")) for g, n in items]
    if not out or any(not isinstance(g, MolecularGas) for g, _ in out):
        raise ValueError("each side must be a MolecularGas, a list of them, or {gas: how many}")
    return out


def _same_atoms(one, other):
    counts = []
    for side in (one, other):
        total = {}
        for gas, n in side:
            for s in gas.molecule.symbols:
                s = "H" if s in ("D", "T") else s
                total[s] = total.get(s, 0) + n
        counts.append(total)
    if counts[0] != counts[1]:
        raise ValueError("both sides must have the same atoms")


def equilibrium_constant(reactants, products, temperature):
    """How far a reaction in a gas goes.

    Parameters
    ----------
    reactants, products : MolecularGas, list or dict
        The gases on both sides, or {gas: how many}. All need their energies.
    temperature : number or Quantity
        In kelvins.

    Returns
    -------
    Num
        The pressures of the products in bar, divided by those of the reactants, each to the power of how many there are.

    Raises
    ------
    ValueError
        If the two sides don't have the same atoms.

    See Also
    --------
    TransitionStateRate : How fast it goes.
    ReactionNetwork : Many reactions.

    Examples
    --------
    Two hydrogen atoms make a molecule, which at 3000 K still falls apart sometimes. D0 is 4.478 eV, and the vibration has half a quantum more:

    >>> atom = MolecularGas([("H", 0, 0, 0)], multiplicity=2)
    >>> molecule = MolecularGas([("H", 0, 0, 0), ("H", 0, 0, 0.7414)], [4161], energy=Quantity(-4.478, "eV") - Quantity(4161 / 2 / 8065.54, "eV"))
    >>> round(equilibrium_constant({atom: 2}, molecule, 3000), 1)                     # tables: about 40
    36.1
    """
    T, left, right = kelvin(temperature), _sides(reactants), _sides(products)
    _same_atoms(left, right)
    change = sum(n * g._gibbs(T, Num(1)) for g, n in right) - sum(n * g._gibbs(T, Num(1)) for g, n in left)
    return _rounded(exp(-change / (gas_constant.value * T)), 10)


class TransitionStateRate:
    """How fast a reaction goes, from the molecules at the start and at the top of the barrier (Eyring, Evans and Polanyi, 1935).

    Parameters
    ----------
    reactants : MolecularGas or list
        One or two gases.
    state : MolecularGas
        The transition state, with one imaginary wave number (below 0).
    products : MolecularGas or list, optional
        Only for Eckart's tunneling.
    tunneling : str, optional
        "wigner", "eckart" or None for none.
    paths : int, optional
        How many equal ways there are that the symmetry numbers of the molecules don't count, such as 2 for a transition state that isn't equal to its mirror image.

    Raises
    ------
    ValueError
        If the atoms differ, there are more than two reactants, or the transition state doesn't have one imaginary wave number.

    See Also
    --------
    MolecularHartreeFock.optimized : Finds the transition state with saddle=True.
    eyring_rate : From the enthalpy and entropy.
    RRKMRate : For molecules with a given energy.

    Notes
    -----
    Everything at the top of the barrier is in balance with the start, and crosses with the frequency ``k_B*T/h``. Nothing comes back. Heavier isotopes have smaller quanta at the start, so they
    react more slowly: the kinetic isotope effect is the ratio of two such rates.

    Examples
    --------
    H + H2 -> H2 + H, with a barrier of 40.2 kJ/mol (9.61 kcal/mol) and the measured shape and vibrations:

    >>> h, h2 = MolecularGas([("H", 0, 0, 0)], multiplicity=2), MolecularGas([("H", 0, 0, 0), ("H", 0, 0, 0.7414)], [4401])
    >>> top = MolecularGas([("H", 0, 0, -0.93), ("H", 0, 0, 0), ("H", 0, 0, 0.93)], [-1510, 910, 910, 2060], Quantity("40.2 kJ/mol"), 2)
    >>> rate = TransitionStateRate([h, h2], top, [h, h2], tunneling="eckart")
    >>> k = rate(1000)
    >>> k.unit, round(k.value * 1e12, 2)
    ('cm^3/s', 1.15)
    """

    def __init__(self, reactants, state, products=None, tunneling=None, paths=1):
        self.reactants, self.state = _sides(reactants), state
        self.products = None if products is None else _sides(products)
        if sum(n for _, n in self.reactants) not in (1, 2):
            raise ValueError("a step has one or two molecules at the start")
        if not isinstance(state, MolecularGas) or len(state.imaginary) != 1:
            raise ValueError("the transition state must have exactly one imaginary wave number, given as a number below 0")
        for other in (self.products, [(state, 1)]):
            if other:
                _same_atoms(self.reactants, other)
        if tunneling not in (None, "wigner", "eckart"):
            raise ValueError('tunneling must be "wigner", "eckart" or None')
        if tunneling == "eckart" and products is None:
            raise ValueError("Eckart's barrier has two sides, so give the products too")
        self.tunneling, self.paths = tunneling, _count_of(paths, "paths", 1)

    def __repr__(self):
        return f"<rate of {' + '.join(g.molecule.formula for g, _ in self.reactants)} over {self.barrier()}>"

    def _up(self, side):
        return self.state._energy + self.state._zero() - sum(n * (g._energy + g._zero()) for g, n in side)

    def barrier(self):
        """How high the barrier is, with the vibrations at the absolute zero, in kJ/mol."""
        return kilojoules(self._up(self.reactants))

    def transmission(self, temperature):
        """How much faster it is because of tunneling."""
        w = self.state.imaginary[0]
        if self.tunneling is None:
            return Num(1)
        if self.tunneling == "wigner":
            return wigner_tunneling(w, temperature)
        up, down = self._up(self.reactants), self._up(self.products)
        return eckart_tunneling(w, up / 1000, down / 1000, temperature)

    def __call__(self, temperature):
        """The rate at a temperature in kelvins: in 1/s for one molecule at the start, and in cm^3/s for two, for each density of molecules."""
        T = kelvin(temperature)
        change = self.state._gibbs(T, Num(1)) - sum(n * g._gibbs(T, Num(1)) for g, n in self.reactants)
        rate = self.paths * self.transmission(T) * boltzmann_constant.value * T / planck_constant.value * exp(-change / (gas_constant.value * T))
        if sum(n for _, n in self.reactants) == 1:
            return Quantity(_rounded(rate, 10), "1/s")
        return Quantity(_rounded(rate * boltzmann_constant.value * T / BAR * 1000000, 10), "cm^3/s")


class RRKMRate:
    """How fast a molecule with a given energy falls apart or changes its shape (Rice, Ramsperger, Kassel and Marcus).

    Parameters
    ----------
    frequencies : list
        The wave numbers of its vibrations in 1/cm.
    state : list
        Those of the transition state, one less.
    barrier : number or Quantity
        How high the transition state is, between the lowest levels, in kJ/mol.
    paths : int, optional
        How many equal ways there are.

    Raises
    ------
    ValueError
        If the transition state doesn't have one vibration less, or the barrier isn't above 0.

    See Also
    --------
    TransitionStateRate : For a given temperature.

    Notes
    -----
    The energy goes around among all vibrations, and now and then enough of it is in the right place. The rate is ``N(E - E0)/(h*rho(E))``, where N counts the states at the top of the barrier and rho
    is the density of states of the molecule. Both are counted exactly (Beyer and Swinehart, 1973), for energies in steps of 10 1/cm. Rotation isn't in it.

    Examples
    --------
    >>> reaction = RRKMRate([500, 800, 1000, 1200, 1500, 3000], [400, 900, 1100, 1400, 2900], 150)
    >>> reaction(140), reaction(200).value > reaction(160).value
    (Quantity('0 1/s'), True)
    >>> slow, fast = reaction.thermal(800, collisions=1e6), reaction.thermal(800)        # few collisions don't bring enough energy
    >>> slow.value < fast.value
    True
    """

    _STEP = 10.0                                                               # in 1/cm

    def __init__(self, frequencies, state, barrier, paths=1):
        self.frequencies = [_positive_number(f, "a wave number") for f in frequencies]
        self.state = [_positive_number(f, "a wave number") for f in state]
        if len(self.state) != len(self.frequencies) - 1:
            raise ValueError("the transition state must have one vibration less, because that one is the way over the barrier")
        self._barrier, self.paths = joules_per_mole(barrier, "the barrier"), _count_of(paths, "paths", 1)
        if not self._barrier > 0:
            raise ValueError("the barrier must be above 0")
        self._top = 0

    def __repr__(self):
        return f"<RRKM rate over {kilojoules(self._barrier)}>"

    def _wave(self, joules):
        """J/mol as 1/cm."""
        return float(joules) / float(gas_constant.value * second_radiation())

    def _count(self, top):
        """The numbers of states in each step of energy, for the molecule and the transition state."""
        n = int(top / self._STEP) + 2
        if n > self._top:
            self._top = n
            self._states = []
            for waves in (self.frequencies, self.state):
                out = [1.0] + [0.0] * (n - 1)
                for w in waves:
                    k = max(1, round(float(w) / self._STEP))
                    for i in range(k, n):
                        out[i] += out[i - k]
                self._states.append(out)
            self._sums, total = [], 0.0
            for c in self._states[1]:
                total += c
                self._sums.append(total)

    def _density(self, place):
        """States for each 1/cm, as a mean over some steps, since single levels are sharp."""
        low, high = max(0, place - 10), min(self._top, place + 11)
        return sum(self._states[0][low:high]) / ((high - low) * self._STEP)

    def _at(self, wave):
        above = wave - self._wave(self._barrier)
        if above < 0:
            return 0.0
        density = self._density(int(wave / self._STEP))
        return self.paths * self._sums[int(above / self._STEP)] / density * 29979245800.0 if density else 0.0

    def states(self, energy):
        """(how many states the molecule has for each kJ/mol, how many states the transition state has up to there) at an energy in kJ/mol above the lowest level."""
        wave = self._wave(joules_per_mole(energy))
        self._count(wave + 200)
        above = wave - self._wave(self._barrier)
        return (_rounded(Num(self._density(int(wave / self._STEP)) * self._wave(1000)), 8),
                Num(self._sums[int(above / self._STEP)]) if above >= 0 else Num(0))

    def __call__(self, energy):
        """The rate of a molecule with this energy in its vibrations, in kJ/mol above the lowest level."""
        wave = self._wave(joules_per_mole(energy))
        self._count(wave + 200)
        return Quantity(_rounded(Num(self._at(wave)), 8), "1/s")

    def thermal(self, temperature, collisions=None):
        """The rate of a gas at a temperature.

        Parameters
        ----------
        temperature : number or Quantity
            In kelvins.
        collisions : number, optional
            How often a molecule is hit, in 1/s, where each hit gives it a new energy. Without it, so often that the energies are always those of the temperature.
        """
        T = float(kelvin(temperature))
        hits = None if collisions is None else float(_positive_number(collisions, "collisions"))
        beta = float(second_radiation()) / T
        low = self._wave(self._barrier)
        far = low + (60 + 3 * len(self.frequencies)) / beta
        self._count(far + 200)
        total, every = 0.0, 0.0
        for i, n in enumerate(self._states[0]):
            every += n * floats.exp(-beta * i * self._STEP)
        for i in range(int(low / self._STEP), int(far / self._STEP)):
            E = i * self._STEP
            if hits is None:                                                   # the density cancels, so the sharp levels don't matter
                k = self.paths * self._sums[max(0, int((E - low) / self._STEP))] * 29979245800.0 if E >= low else 0.0
                total += k * self._STEP * floats.exp(-beta * E)
            else:
                k = self._at(E)
                total += self._density(i) * self._STEP * floats.exp(-beta * E) * k * hits / (k + hits)
        return Quantity(_rounded(Num(total / every), 8), "1/s")
