"""How fast reactions go, and why they get faster when it's warm: Arrhenius, Eyring, collisions, tunneling and Marcus."""

from ..constants import avogadro_constant, boltzmann_constant, elementary_charge, gas_constant, hartree_energy, planck_constant, reduced_planck_constant, atomic_mass
from ..core import float_functions as floats
from ..core.functions import exp, ln, pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_physics.rotation import kelvin, second_radiation
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _positive_number

__all__ = ["ArrheniusRate", "eyring_rate", "collision_rate", "diffusion_limited_rate", "marcus_rate", "wigner_tunneling", "eckart_tunneling"]


def joules_per_mole(x, what="the energy"):
    """An energy as J/mol. Plain numbers are in kJ/mol, and a Quantity can be for each mole or for each molecule."""
    if isinstance(x, Quantity):
        try:
            return Num(x.to("J/mol").value)
        except ValueError:
            return Num(x.to("J").value) * avogadro_constant.value
    return _real(x, what) * 1000


def kilojoules(x, digits=12):
    return Quantity(_rounded(Num(x) / 1000, digits), "kJ/mol")


def hartrees_to_joules():
    """One hartree for each molecule, in J/mol."""
    return Num(hartree_energy.value) * avogadro_constant.value


class ArrheniusRate:
    """A rate that grows with the temperature as Arrhenius (1889) found: k = A*(T/298.15)^n*exp(-Ea/(R*T)).

    Parameters
    ----------
    factor : number
        A, in the unit that the rate has, for example 1/s.
    energy : number or Quantity
        Ea, the energy that it takes, in kJ/mol, or with a unit.
    power : number, optional
        n, for rates that don't follow the simple law exactly.

    Raises
    ------
    ValueError
        If the factor or a temperature isn't above 0.

    See Also
    --------
    eyring_rate : From the enthalpy and entropy of a transition state.
    TransitionStateRate : From the molecules themselves.

    Examples
    --------
    >>> rate = ArrheniusRate(1e13, 100)
    >>> round(rate(300), 8), round(rate(310) / rate(300), 2)                      # ten degrees more
    (0.0000388, 3.64)
    >>> fitted = ArrheniusRate.fit([300, 320, 350], [rate(300), rate(320), rate(350)])
    >>> fitted.energy
    Quantity('100 kJ/mol')
    """

    def __init__(self, factor, energy, power=0):
        self.factor, self.power = _positive_number(factor, "factor"), _real(power, "power")
        self._energy = joules_per_mole(energy)

    def __repr__(self):
        return f"ArrheniusRate({self.factor}, {self._energy / 1000}{f', {self.power}' if self.power else ''})"

    @property
    def energy(self):
        """Ea, the energy that it takes."""
        return kilojoules(self._energy)

    def __call__(self, temperature):
        """The rate at a temperature in kelvins."""
        T = kelvin(temperature)
        return _rounded(self.factor * (T / Num("298.15")) ** self.power * exp(-self._energy / (gas_constant.value * T)), 15)

    def activation_energy(self, temperature):
        """The energy from how steep ln(k) is at a temperature: Ea + n*R*T."""
        return kilojoules(self._energy + self.power * gas_constant.value * kelvin(temperature))

    @staticmethod
    def fit(temperatures, rates, power=0):
        """The law that fits best to some measured rates, by a line through ln(k) against 1/T."""
        T, k = [kelvin(t) for t in temperatures], [_positive_number(r, "a rate") for r in rates]
        if len(T) != len(k) or len(set(T)) < 2:
            raise ValueError("this needs as many rates as temperatures, and at least two")
        power = _real(power, "power")
        x, y = [1 / t for t in T], [ln(r) - power * ln(t / Num("298.15")) for r, t in zip(k, T)]
        mx, my = sum(x) / len(x), sum(y) / len(y)
        slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sum((a - mx) ** 2 for a in x)
        return ArrheniusRate(_rounded(exp(my - slope * mx), 12), _rounded(-slope * gas_constant.value / 1000, 12), power)


def eyring_rate(temperature, enthalpy, entropy=0):
    """The rate of a reaction of one molecule from the enthalpy and entropy of its transition state.

    Parameters
    ----------
    temperature : number or Quantity
        In kelvins.
    enthalpy : number or Quantity
        How far the transition state is above the start, in kJ/mol.
    entropy : number or Quantity, optional
        How much more entropy it has, in J/(mol K).

    Returns
    -------
    Quantity
        The rate in 1/s: k_B*T/h*exp(S/R - H/(R*T)).

    Raises
    ------
    ValueError
        If the temperature isn't above 0.

    See Also
    --------
    TransitionStateRate : Both from the shapes and vibrations of the molecules.
    ArrheniusRate : With a factor that was measured.

    Examples
    --------
    >>> round(eyring_rate(298.15, 80).value, 4)
    0.06
    """
    T = kelvin(temperature)
    S = Num(entropy.to("J/(mol K)").value) if isinstance(entropy, Quantity) else _real(entropy, "the entropy")
    R = gas_constant.value
    return Quantity(_rounded(boltzmann_constant.value * T / planck_constant.value * exp(S / R - joules_per_mole(enthalpy, "the enthalpy") / (R * T)), 12), "1/s")


def collision_rate(temperature, mass, diameter, energy=0):
    """How often two kinds of molecules in a gas hit each other, or hit hard enough, for each of their densities.

    Parameters
    ----------
    temperature : number or Quantity
        In kelvins.
    mass : number or (number, number)
        The reduced mass in atomic mass units, or the two masses.
    diameter : number
        How near their centers must come, in angstrom.
    energy : number or Quantity, optional
        The energy along the line between them that it takes, in kJ/mol.

    Returns
    -------
    Quantity
        In cm^3/s. Times both densities it's the number of collisions for each volume and time.

    Raises
    ------
    ValueError
        If a number isn't above 0.

    See Also
    --------
    MolecularGas : Their entropy and heat.
    diffusion_limited_rate : In a liquid.

    Examples
    --------
    >>> nitrogen = collision_rate(300, (28, 28), 3.7)
    >>> nitrogen.unit, round(nitrogen.value * 1e10, 2)
    ('cm^3/s', 2.9)
    """
    T = kelvin(temperature)
    if isinstance(mass, (tuple, list)):
        a, b = (_positive_number(m, "a mass") for m in mass)
        mass = a * b / (a + b)
    m, d = _positive_number(mass, "mass") * atomic_mass.value, _positive_number(diameter, "diameter") * Num("1e-8")
    speed = sqrt(8 * boltzmann_constant.value * T / (pi() * m)) * 100
    return Quantity(_rounded(pi() * d * d * speed * exp(-joules_per_mole(energy) / (gas_constant.value * T)), 12), "cm^3/s")


def diffusion_limited_rate(diffusion, distance):
    """The fastest that two kinds of molecules in a liquid can react: as soon as they meet (Smoluchowski, 1917).

    Parameters
    ----------
    diffusion : number
        The sum of both diffusion constants in cm^2/s.
    distance : number
        How near they must come, in angstrom.

    Returns
    -------
    Quantity
        4*pi*D*R in l/(mol s).

    Raises
    ------
    ValueError
        If a number isn't above 0.

    See Also
    --------
    collision_rate : In a gas.

    Examples
    --------
    >>> round(diffusion_limited_rate(2e-5, 5).value / 1e9, 2)
    7.57
    """
    D, R = _positive_number(diffusion, "diffusion"), _positive_number(distance, "distance") * Num("1e-8")
    return Quantity(_rounded(4 * pi() * D * R * avogadro_constant.value / 1000, 12), "l/(mol s)")


def marcus_rate(temperature, coupling, reorganization, energy=0):
    """How fast an electron jumps from one molecule to another one (Marcus, 1956).

    Parameters
    ----------
    temperature : number or Quantity
        In kelvins.
    coupling : number
        How strongly the two states are coupled, in eV.
    reorganization : number
        What it costs to bring everything around to the places that fit after the jump, in eV.
    energy : number, optional
        The free energy after the jump minus that before, in eV. Below 0 it's given off.

    Returns
    -------
    Quantity
        The rate in 1/s.

    Raises
    ------
    ValueError
        If the temperature or the reorganization isn't above 0.

    See Also
    --------
    eyring_rate : When atoms move, and not only electrons.

    Notes
    -----
    The barrier is ``(reorganization + energy)^2/(4*reorganization)``. So the rate is largest if exactly the reorganization is given off, and gets slower again
    if it's more, which nobody believed until it was measured in 1984.

    Examples
    --------
    >>> [round(marcus_rate(300, 0.001, 1, -E).value / 1e6, 3) for E in (0, 0.5, 1, 1.5)]
    [1.057, 1492.823, 16747.967, 1492.823]
    """
    T, L = kelvin(temperature), _positive_number(reorganization, "reorganization")
    V, E = _real(coupling, "coupling"), _real(energy, "the energy")
    e = Num(elementary_charge.value)
    heat = boltzmann_constant.value * T / e                                     # in eV
    rate = 2 * pi() / reduced_planck_constant.value * e * V ** 2 / sqrt(4 * pi() * L * heat) * exp(-(L + E) ** 2 / (4 * L * heat))
    return Quantity(_rounded(rate, 12), "1/s")


def wigner_tunneling(wave_number, temperature):
    """How much faster a reaction is because atoms also go through the barrier, if it isn't much (Wigner, 1932).

    Parameters
    ----------
    wave_number : number
        The imaginary wave number at the top of the barrier, in 1/cm. Its sign doesn't matter.
    temperature : number or Quantity
        In kelvins.

    Returns
    -------
    Num
        The factor 1 + (h*c*w/(k_B*T))^2/24.

    Raises
    ------
    ValueError
        If the temperature isn't above 0.

    See Also
    --------
    eckart_tunneling : For more than a factor of about 2.

    Examples
    --------
    >>> round(wigner_tunneling(1000, 300), 3)
    1.958
    """
    return _rounded(1 + (second_radiation() * _real(wave_number, "the wave number") / kelvin(temperature)) ** 2 / 24, 12)


def eckart_tunneling(wave_number, forward, backward, temperature):
    """How much faster a reaction is because atoms also go through the barrier, for a barrier with Eckart's shape (1930).

    Parameters
    ----------
    wave_number : number
        The imaginary wave number at the top of the barrier, in 1/cm.
    forward, backward : number or Quantity
        How high the barrier is from both sides, in kJ/mol.
    temperature : number or Quantity
        In kelvins.

    Returns
    -------
    Num
        The rate divided by that without tunneling.

    Raises
    ------
    ValueError
        If a height or the temperature isn't above 0.

    See Also
    --------
    wigner_tunneling : The first correction only.
    PiecewisePotential : Barriers of other shapes.

    Notes
    -----
    The chance to get through this barrier is known exactly for each energy, and its mean over the energies at the temperature gives the factor. The steps are those of Johnston and Heicklen (1962).

    Examples
    --------
    >>> round(eckart_tunneling(1000, 40, 40, 300), 2), round(eckart_tunneling(1000, 40, 40, 150), 1)
    (3, 667.1)
    """
    w, T = abs(float(_real(wave_number, "the wave number"))), float(kelvin(temperature))
    sides = [float(joules_per_mole(E, "a height")) / float(avogadro_constant.value) for E in (forward, backward)]
    if min(sides) <= 0:
        raise ValueError("the barrier must be above both sides")
    if not w:
        return Num(1)
    heat, quantum = float(boltzmann_constant.value) * T, float(planck_constant.value) * 29979245800.0 * w
    a1, a2 = (2 * floats.pi * E / quantum for E in sides)
    down = 1 / floats.sqrt(a1) + 1 / floats.sqrt(a2)
    u, v1 = quantum / heat, sides[0] / heat
    d2 = a1 * a2 - floats.pi ** 2 / 4

    def through(x):                                                             # the chance at the energy x*V1
        a = 2 * floats.sqrt(a1 * x) / down
        b = 2 * floats.sqrt(max(x * a1 + a2 - a1, 0.0)) / down
        # everything is divided by the largest exponential
        d = 2 * floats.sqrt(abs(d2))
        top = max(a + b, d if d2 > 0 else 0.0)

        def cosh(y):
            return (floats.exp(y - top) + floats.exp(-y - top)) / 2
        last = cosh(d) if d2 > 0 else floats.cos(d) * floats.exp(-top)
        return 1 - (cosh(a - b) + last) / (cosh(a + b) + last)
    low = max(0.0, 1 - sides[1] / sides[0])
    # the integral of chance*exp(-E/kT) from the higher side, in pieces
    from ..quantum_mechanics.many import _panels
    total, far = 0.0, 1 + 40 / v1
    width = min(0.25, 3 / v1, 0.5 * u / v1)
    places = [low]
    while places[-1] < far:
        places.append(places[-1] + width)
        width *= 1.02
    for x, c in _panels(places, 8):
        total += c * through(x) * floats.exp(v1 * (1 - x))
    return _rounded(Num(v1 * total), 9)
