"""Gases of bosons and fermions, the integrals they need, and the heat capacity of solids."""

from ..constants import physical
from ..core.functions import exp, ln, pi
from ..core.num import Num
from ..core.precision import _special, _whole_number
from ..number_theory.combinatorics import factorial
from ..special.gamma_family import gamma
from ..special.zeta_family import polylog, zeta
from .potentials import _si
from .quantities import Quantity

__all__ = ["QuantumGas", "fermi_dirac_integral", "bose_einstein_integral", "debye_function",
           "debye_heat_capacity"]


@_special
def fermi_dirac_integral(j, x):
    """The complete Fermi-Dirac integral F_j(x).

    Parameters
    ----------
    j : number
        The order, above -1 or any other real number by continuation.
    x : number
        A real number, usually mu/(k_B*T).

    Returns
    -------
    Num
        The integral of ``t**j/(exp(t - x) + 1)`` over t from 0 to infinity, divided by gamma(j + 1).

    See Also
    --------
    bose_einstein_integral : The same for bosons.
    polylog : F_j(x) is -polylog(j + 1, -exp(x)).
    QuantumGas : Uses it.

    Notes
    -----
    Some books leave out the division by gamma(j + 1). The derivative of F_j is F_(j-1).

    Examples
    --------
    >>> fermi_dirac_integral(0.5, 1)
    Num('1.5756407761513002307900663608584912850285897982649')
    >>> fermi_dirac_integral(0, 2) == ln(1 + exp(2))
    True
    """
    j, x = Num(j), Num(x)
    if not (j.is_real() and x.is_real()):
        raise ValueError("fermi_dirac_integral needs real numbers")
    return -polylog(j + 1, -exp(x)).real


@_special
def bose_einstein_integral(j, x):
    """The complete Bose-Einstein integral G_j(x).

    Parameters
    ----------
    j : number
        The order.
    x : number
        A real number that isn't positive, usually mu/(k_B*T).

    Returns
    -------
    Num
        The integral of ``t**j/(exp(t - x) - 1)`` over t from 0 to infinity, divided by gamma(j + 1).

    Raises
    ------
    ValueError
        If x is positive, or if it is 0 and j is 0 or less, where the integral is infinite.

    See Also
    --------
    fermi_dirac_integral : The same for fermions.
    polylog : G_j(x) is polylog(j + 1, exp(x)).

    Examples
    --------
    >>> bose_einstein_integral(0.5, 0) == zeta(1.5)
    True
    >>> bose_einstein_integral(3, -1)
    Num('0.37703727692432028724411715799344851317489608215805')
    """
    j, x = Num(j), Num(x)
    if not (j.is_real() and x.is_real()):
        raise ValueError("bose_einstein_integral needs real numbers")
    if x > 0 or not x and j <= 0:
        raise ValueError("the Bose-Einstein integral needs x < 0, or x = 0 with j > 0")
    return polylog(j + 1, exp(x)).real


@_special
def debye_function(n, x):
    """The Debye function D_n(x).

    Parameters
    ----------
    n : int
        The order, 1 or more. For solids it is 3.
    x : number
        A real number.

    Returns
    -------
    Num
        ``n/x**n`` times the integral of ``t**n/(exp(t) - 1)`` over t from 0 to x. At 0 it is 1.

    Raises
    ------
    ValueError
        If n isn't a positive whole number, or x isn't real.

    See Also
    --------
    debye_heat_capacity : The heat capacity of a solid.

    Examples
    --------
    >>> debye_function(3, 1)
    Num('0.67441556407781468009961862931876299913849450372859')
    >>> debye_function(1, 0)
    Num('1')
    """
    n, x = _whole_number(n, "debye_function"), Num(x)
    if n < 1 or not x.is_real():
        raise ValueError("debye_function needs a whole number n of 1 or more, and a real x")
    if not x:
        return Num(1)
    if x < 0:
        return debye_function(n, -x) - n * x / (n + 1)
    digits = Num.precision
    try:
        if x < 1:                                         # everything cancels down to x**n
            Num.precision = digits + (n + 1) * (1 + int(-ln(x) / ln(Num(10)))) + n
        # what is missing from the integral up to infinity
        rest = sum((Num(factorial(n)) / factorial(n - k) * x ** (n - k) * polylog(k + 1, exp(-x))
                    for k in range(n + 1)), Num(0))
        return n * (factorial(n) * zeta(n + 1) - rest) / x ** n
    finally:
        Num.precision = digits


def debye_heat_capacity(T, T_D, n=1):
    """The heat capacity of a solid, as Debye worked it out.

    Parameters
    ----------
    T : str, Quantity or number
        The temperature, in K if it is a plain number.
    T_D : str, Quantity or number
        The Debye temperature of the solid, such as 343 K for copper.
    n : str, Quantity or number, optional
        The amount of atoms, in moles. By default 1.

    Returns
    -------
    Quantity
        The heat capacity at constant volume, in J/K.

    Raises
    ------
    ValueError
        If a temperature isn't positive.

    See Also
    --------
    debye_function : What it is made of.
    physics_equations : The topic "solids" has the laws for low and high temperatures.

    Examples
    --------
    A mole of copper at room temperature, nearly 3*R:

    >>> f"{debye_heat_capacity('298 K', '343 K'):.4}"
    '23.37 J/K'
    """
    T, T_D, n = _si(T, "K"), _si(T_D, "K"), _si(n, "mol")
    if T <= 0 or T_D <= 0:
        raise ValueError("the temperatures must be positive")
    digits = Num.precision
    try:
        Num.precision = digits + 10
        x = T_D / T
        C = 3 * n * physical.gas_constant.value * (4 * debye_function(3, x) - 3 * x / (exp(x) - 1))
    finally:
        Num.precision = digits
    return Quantity(C + 0, "J/K")


class QuantumGas:
    """A gas of bosons or fermions that move freely, at any temperature.

    Parameters
    ----------
    kind : str
        "bosons" or "fermions".
    mass : str, Quantity, PhysicalConstant or number
        The mass of a particle, in kg if it is a plain number.
    density : str, Quantity or number
        How many particles there are in a volume, in 1/m^3 if it is a plain number.
    states : int, optional
        How many directions the spin has. By default 2 for fermions, as for electrons, and 1 for
        bosons.

    Raises
    ------
    ValueError
        If the kind is another one, or a number isn't positive.

    See Also
    --------
    EnergyLevels.particles : A fixed number of particles in any levels.
    fermi_dirac_integral, bose_einstein_integral : The integrals behind it.
    ideal_gas : What it becomes when it is warm and thin.

    Notes
    -----
    The particles don't push each other and are much slower than light. All answers are for each
    particle, and T is in K if it is a plain number.

    Examples
    --------
    The electrons in copper, which are hardly warmer at room temperature than at absolute zero:

    >>> copper = QuantumGas("fermions", electron_mass, "8.49e28 1/m^3")
    >>> f"{copper.fermi_energy.to('eV'):.4}, {copper.fermi_temperature:.4}"
    '7.044 eV, 81740 K'
    >>> f"{copper.chemical_potential('300 K').to('eV'):.4}"
    '7.044 eV'
    >>> f"{copper.pressure('300 K').to('GPa'):.4}"
    '38.33 GPa'

    Rubidium atoms that condense:

    >>> atoms = QuantumGas("bosons", "86.909 u", "1e20 1/m^3")
    >>> f"{atoms.critical_temperature.to('nK'):.4}"
    '398.3 nK'
    >>> f"{atoms.condensate_fraction('200 nK'):.3}"
    '0.644'
    """

    def __init__(self, kind, mass, density, states=None):
        if kind not in ("bosons", "fermions"):
            raise ValueError(f'the kind must be "bosons" or "fermions", not {kind!r}')
        self.kind = kind
        self._m, self._rho = _si(mass, "kg"), _si(density, "1/m^3")
        self.states = states = (2 if kind == "fermions" else 1) if states is None else states
        if self._m <= 0 or self._rho <= 0:
            raise ValueError("the mass and the density must be positive")
        if isinstance(states, bool) or states != int(states) or states < 1:
            raise ValueError("states must be a whole number, 1 or more")

    def __repr__(self):
        return f"<QuantumGas: {self.kind} of {self.mass:.5}, {self.density:.5}>"

    @property
    def mass(self):
        """The mass of a particle."""
        return Quantity(self._m, "kg")

    @property
    def density(self):
        """The number of particles in a volume."""
        return Quantity(self._rho, "1/m^3")

    def _only(self, kind, what):
        if self.kind != kind:
            raise ValueError(f"only {kind} have a {what}")

    @property
    def fermi_energy(self):
        """The highest energy of the fermions at absolute zero."""
        self._only("fermions", "Fermi energy")
        k = (6 * pi() ** 2 * self._rho / self.states).root(3)
        return Quantity((physical.reduced_planck_constant.value * k) ** 2 / (2 * self._m), "J")

    @property
    def fermi_temperature(self):
        """The Fermi energy as a temperature. Far below it, the fermions behave as at 0 K."""
        return (self.fermi_energy / Quantity(physical.boltzmann_constant)).to("K")

    @property
    def critical_temperature(self):
        """The temperature below which many of the bosons are in the lowest state."""
        self._only("bosons", "critical temperature")
        h, k = physical.planck_constant.value, physical.boltzmann_constant.value
        part = (self._rho / (self.states * zeta(Num("1.5")))).root(3) ** 2
        return Quantity(h ** 2 / (2 * pi() * self._m * k) * part, "K")

    def condensate_fraction(self, T):
        """The part of the bosons that is in the lowest state.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num
            From 0 to 1. It is 0 above the critical temperature.

        Examples
        --------
        >>> atoms = QuantumGas("bosons", "4.0026 u", "2.18e28 1/m^3")
        >>> atoms.condensate_fraction("5 K")
        Num('0')
        """
        ratio = _temperature(T) / self.critical_temperature.value
        return Num(0) if ratio >= 1 else 1 - ratio * ratio.sqrt()

    def _integral(self, j, x):
        return (fermi_dirac_integral if self.kind == "fermions" else bose_einstein_integral)(j, x)

    def _solved(self, T):
        """k_B*T, and mu/(k_B*T), which is 0 for a condensate."""
        T = _temperature(T)
        kT = physical.boltzmann_constant.value * T
        # the particles in a box as large as the thermal wavelength, for each spin
        filled = self._rho / self.states * (
            physical.planck_constant.value ** 2 / (2 * pi() * self._m * kT)).sqrt() ** 3
        half = Num("0.5")
        if self.kind == "bosons" and filled >= zeta(Num("1.5")):
            return kT, Num(0)
        if self.kind == "fermions" and filled > 1:       # near the Fermi energy
            x = (filled * gamma(Num("2.5"))).root(3) ** 2
        else:
            x = ln(filled / (1 + filled / 3)) if self.kind == "fermions" else ln(filled)
        low, high = None, Num(0) if self.kind == "bosons" else None
        if self.kind == "bosons":                        # near 0, filled is zeta(1.5) - 2*sqrt(-pi*x)
            x = min(x, Num("-1e-30")) if filled < 1 else \
                -((zeta(Num("1.5")) - filled) ** 2) / (4 * pi())
        tiny = Num(10) ** (-Num.precision * 3 // 5)       # each step doubles the right digits
        for _ in range(200):
            gap = self._integral(half, x) - filled
            if gap > 0:
                high = x
            else:
                low = x
            new = x - gap / self._integral(-half, x)
            if low is not None and new <= low or high is not None and new >= high:
                new = (low + high) / 2 if None not in (low, high) else \
                    2 * x - 1 if low is None else x + 1
            if abs(new - x) <= tiny * abs(new):
                return kT, new
            x = new
        return kT, x

    def _answer(self, rule, T, unit):
        digits = Num.precision
        try:
            Num.precision = digits + 15
            value = rule(*self._solved(T))
        finally:
            Num.precision = digits
        return Quantity(value + 0, unit)

    def _energy_share(self, x):
        """The energy of a particle over 3/2 k_B*T."""
        return self._integral(Num("1.5"), x), self._integral(Num("0.5"), x)

    def _shares(self, T, x):
        """The same, where only the part of the bosons outside the condensate counts."""
        top, below = self._energy_share(x)
        moving = 1 - self.condensate_fraction(T) if self.kind == "bosons" else 1
        return moving * top / below

    def chemical_potential(self, T):
        """The chemical potential.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Quantity
            In J, for a particle. It is 0 for a condensate.

        Examples
        --------
        >>> gas = QuantumGas("fermions", "3.016 u", "1e26 1/m^3")
        >>> gas.chemical_potential("1 K") < 0
        True
        """
        return self._answer(lambda kT, x: kT * x, T, "J")

    def energy(self, T):
        """The average energy of a particle.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Quantity
            In J.

        Examples
        --------
        >>> gas = QuantumGas("fermions", electron_mass, "1e28 1/m^3")
        >>> f"{gas.energy('1 K') / gas.fermi_energy:.6}"
        '0.6'
        """
        return self._answer(lambda kT, x: 3 * kT / 2 * self._shares(T, x), T, "J")

    def pressure(self, T):
        """The pressure, two thirds of the energy in a volume.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Quantity
            In Pa.

        Examples
        --------
        A warm, thin gas is an ideal gas:

        >>> f"{QuantumGas('bosons', '4.0026 u', '1e24 1/m^3').pressure('300 K'):.5}"
        '4141.9 Pa'
        """
        return self._answer(lambda kT, x: self._rho * kT * self._shares(T, x), T, "Pa")

    def entropy(self, T):
        """The entropy for each particle.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Quantity
            In J/K.

        Examples
        --------
        >>> gas = QuantumGas("bosons", "87 u", "1e20 1/m^3")
        >>> gas.entropy("100 nK") < gas.entropy("200 nK")
        True
        """
        k = physical.boltzmann_constant.value
        return self._answer(lambda kT, x: k * (5 * self._shares(T, x) / 2 - x), T, "J/K")

    def heat_capacity(self, T):
        """The heat capacity at constant volume for each particle.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Quantity
            In J/K. It is 3/2 k_B when the gas is warm.

        Examples
        --------
        It has a peak where bosons start to condense:

        >>> gas = QuantumGas("bosons", "87 u", "1e20 1/m^3")
        >>> C = gas.heat_capacity(gas.critical_temperature) / Quantity(boltzmann_constant)
        >>> f"{C:.5}"
        '1.9257'
        """
        k = physical.boltzmann_constant.value

        def rule(kT, x):
            C = 15 * self._shares(T, x) / 4
            if x or self.kind == "fermions":
                C -= 9 * self._integral(Num("0.5"), x) / (4 * self._integral(Num("-0.5"), x))
            return k * C
        return self._answer(rule, T, "J/K")


def _temperature(T):
    T = _si(T, "K")
    if T <= 0:
        raise ValueError("the temperature must be positive")
    return T
