"""Electrons that move freely in a metal: like balls (Drude) and like waves (Sommerfeld)."""

from ..constants import avogadro_constant, bohr_magneton, bohr_radius, boltzmann_constant, electron_mass, elementary_charge, reduced_planck_constant, speed_of_light
from ..constants import vacuum_permeability, vacuum_permittivity
from ..core.functions import pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..physics.quantum_gases import QuantumGas

__all__ = ["DrudeMetal", "SommerfeldMetal"]

# Free electrons in 1e22/cm^3, and the resistivity at 0 degrees Celsius in microohm centimeters (Ashcroft and Mermin, 1976, tables 1.1 and 1.2)
_METALS = {"Li": ("4.70", "8.55"), "Na": ("2.65", "4.2"), "K": ("1.40", "6.1"), "Rb": ("1.15", "11.0"), "Cs": ("0.91", "18.8"), "Cu": ("8.47", "1.56"), "Ag": ("5.86", "1.51"),
           "Au": ("5.90", "2.04"), "Be": ("24.7", "2.8"), "Mg": ("8.61", "3.9"), "Ca": ("4.61", "3.43"), "Sr": ("3.55", "23"), "Ba": ("3.15", "60"), "Nb": ("5.56", "15.2"),
           "Fe": ("17.0", "8.9"), "Zn": ("13.2", "5.5"), "Cd": ("9.27", "6.8"), "Al": ("18.1", "2.45"), "Ga": ("15.4", "13.6"), "In": ("11.5", "8.0"), "Tl": ("10.5", "15"),
           "Sn": ("14.8", "10.6"), "Pb": ("13.2", "19.0")}


def _in(x, unit, what, zero=False):
    """A number in an SI unit, from a plain one or a quantity."""
    if isinstance(x, str):
        try:
            x = Num(x)
        except ValueError:
            x = Quantity(x)
    x = Num(x.to(unit).value) if isinstance(x, Quantity) else _real(x, what)
    if x < 0 or not (x or zero):
        raise ValueError(f"{what} must be {'0 or more' if zero else 'above 0'}")
    return x


def _out(x, unit, digits=12):
    return Quantity(_rounded(Num(x), digits), unit)


def _density(metal):
    if isinstance(metal, str) and metal in _METALS:
        return Num(_METALS[metal][0]) * 10 ** 28
    try:
        return _in(metal, "1/m^3", "the density")
    except ValueError as error:
        if isinstance(metal, str) and "must be" not in str(error):
            raise ValueError(f"{metal!r} isn't a density, or one of {', '.join(_METALS)}") from None
        raise


class DrudeMetal:
    """A metal as a gas of charged balls that hit something every now and then (Drude, 1900).

    Parameters
    ----------
    metal : str, Quantity or number
        One of 23 metals such as "Cu", or the number of electrons in each m^3.
    time : str, Quantity or number, optional
        How long an electron flies on average until it hits something, in seconds. Known metals have it from their resistivity at 0 degrees Celsius.
    mass : number, optional
        The mass of an electron in this material, in masses of a free one.
    charge : int, optional
        -1 for electrons, or 1 for holes.

    Raises
    ------
    ValueError
        If there is no such metal, or the time is missing.

    See Also
    --------
    SommerfeldMetal : With quantum mechanics, for heat and energies.
    Plasma : Gases of charges.

    Examples
    --------
    >>> copper = DrudeMetal("Cu")
    >>> f"{copper.time.to('fs'):.3}", f"{copper.conductivity():.3}"
    ('26.9 fs', '64100000 S/m')
    >>> f"{copper.plasma_wavelength().to('nm'):.3}"                            # light with shorter waves goes through
    '115 nm'
    """

    def __init__(self, metal, time=None, mass=1, charge=-1):
        self._n, self._m = _density(metal), _in(mass, "", "the mass") * electron_mass.value
        if charge not in (-1, 1):
            raise ValueError("the charge must be -1 or 1")
        self.charge = charge
        if time is not None:
            self._time = _in(time, "s", "the time")
        elif isinstance(metal, str) and metal in _METALS:
            self._time = self._m / (self._n * elementary_charge.value ** 2 * Num(_METALS[metal][1]) * Num("1e-8"))
        else:
            raise ValueError("this needs the time between two hits")

    def __repr__(self):
        return f"<DrudeMetal: {self.density:.4}, {self.time:.4}>"

    @property
    def density(self):
        """The number of electrons in a volume."""
        return _out(self._n, "1/m^3")

    @property
    def time(self):
        """The mean time between two hits."""
        return _out(self._time, "s")

    def _sigma(self):
        return self._n * elementary_charge.value ** 2 * self._time / self._m

    def conductivity(self, frequency=0):
        """The conductivity, for an electric field that goes up and down with a frequency in Hz. Then it's a complex number, for fields like exp(-i*omega*t).

        >>> f"{DrudeMetal('Cu').conductivity('1 THz').value.real / DrudeMetal('Cu').conductivity().value:.3}"
        '0.972'
        """
        w = 2 * pi() * _in(frequency, "Hz", "the frequency", True)
        sigma = self._sigma()
        return _out(sigma, "S/m") if not w else Quantity(sigma / (1 - Num(0, w * self._time)), "S/m")

    def mobility(self):
        """How fast the electrons drift in a field of 1 V/m."""
        return _out(elementary_charge.value * self._time / self._m, "m^2/(V s)")

    def hall_coefficient(self):
        """Hall's coefficient 1/(n*q). It's below 0 for electrons.

        >>> f"{DrudeMetal('Cu').hall_coefficient().to('cm^3/C'):.3}"              # measured: -5e-5
        '-0.0000737 cm^3/C'
        """
        return _out(1 / (self.charge * self._n * elementary_charge.value), "m^3/C")

    def resistivity_matrix(self, field):
        """The 2 x 2 matrix of the resistivity across a magnetic field along z, in ohm*m. The field is in teslas.

        >>> [[round(x * 10**6, 3) for x in row] for row in DrudeMetal("1e24 1/m^3", "1 ps").resistivity_matrix(2).entries]
        [[35.487, 12.483], [-12.483, 35.487]]
        """
        from ..core.matrix import Matrix
        B = Num(field.to("T").value) if isinstance(field, Quantity) else Num(Quantity(field).to("T").value) if isinstance(field, str) else _real(field, "the field")
        along, across = _rounded(1 / self._sigma(), 12), _rounded(B / (self.charge * self._n * elementary_charge.value), 12)
        return Matrix([[along, -across], [across, along]])

    def plasma_frequency(self):
        """How often all electrons swing together in a second. Slower light is thrown back."""
        return _out(self._plasma() / (2 * pi()), "Hz")

    def _plasma(self):
        return sqrt(self._n * elementary_charge.value ** 2 / (vacuum_permittivity.value * self._m))

    def plasma_wavelength(self):
        """The wavelength of light with that frequency."""
        return _out(2 * pi() * speed_of_light.value / self._plasma(), "m")

    def permittivity(self, frequency, background=1):
        """The relative permittivity at a frequency in Hz, a complex number. `background` is the part of the electrons that aren't free."""
        w = 2 * pi() * _in(frequency, "Hz", "the frequency")
        return _real(background, "the background") - self._plasma() ** 2 / (w * (w + Num(0, 1 / self._time)))

    def refractive_index(self, frequency, background=1):
        """The complex refractive index. Its imaginary part says how quickly light gets weak."""
        root = self.permittivity(frequency, background).sqrt()
        return root if root.imag >= 0 else -root

    def reflectivity(self, frequency, background=1):
        """How much of the light is thrown back that comes straight from air, from 0 to 1.

        >>> [round(DrudeMetal("Al").reflectivity(f), 3) for f in ("500 THz", "3000 THz", "5000 THz")]
        [0.99, 0.983, 0.046]
        """
        n = self.refractive_index(frequency, background)
        return _rounded(abs((n - 1) / (n + 1)) ** 2, 12)

    def skin_depth(self, frequency):
        """How deep a field with this frequency gets in until it's 1/e as strong.

        >>> f"{DrudeMetal('Cu').skin_depth('50 Hz').to('mm'):.3}"
        '8.89 mm'
        """
        w = 2 * pi() * _in(frequency, "Hz", "the frequency")
        k = w / speed_of_light.value * self.refractive_index(frequency)
        return _out(1 / k.imag, "m")


class SommerfeldMetal:
    """A metal as a gas of free electrons that obey Pauli's rule (Sommerfeld, 1927).

    Parameters
    ----------
    metal : str, Quantity or number
        One of 23 metals such as "Cu", or the number of electrons in each m^3.
    mass : number, optional
        The mass of an electron in this material, in masses of a free one.

    Raises
    ------
    ValueError
        If there is no such metal.

    See Also
    --------
    DrudeMetal : Currents and light.
    QuantumGas : The same gas for any particles.
    debye_heat_capacity : The heat that the atoms take up.

    Examples
    --------
    >>> copper = SommerfeldMetal("Cu")
    >>> f"{copper.fermi_energy.to('eV'):.3}", f"{copper.fermi_temperature:.3}", f"{copper.fermi_velocity:.3}"
    ('7.03 eV', '81600 K', '1570000 m/s')
    >>> f"{copper.heat_capacity_constant().to('mJ/(mol K^2)'):.3}"               # measured: 0.69
    '0.503 mJ/(mol K^2)'
    """

    def __init__(self, metal, mass=1):
        self._n, self._m = _density(metal), _in(mass, "", "the mass") * electron_mass.value
        self.gas = QuantumGas("fermions", Quantity(self._m, "kg"), Quantity(self._n, "1/m^3"))
        self._k = (3 * pi() ** 2 * self._n).root(3)
        self._E = (reduced_planck_constant.value * self._k) ** 2 / (2 * self._m)

    def __repr__(self):
        return f"<SommerfeldMetal: {self.density:.4}>"

    @property
    def density(self):
        """The number of electrons in a volume."""
        return _out(self._n, "1/m^3")

    @property
    def spacing(self):
        """r_s: the radius of a ball that has one electron, in Bohr radii. 2 to 6 in metals."""
        return _rounded((3 / (4 * pi() * self._n)).root(3) / bohr_radius.value, 12)

    @property
    def fermi_wave_number(self):
        """The length of the shortest waves at absolute zero, as a wave number."""
        return _out(self._k / 10 ** 10, "1/angstrom")

    @property
    def fermi_energy(self):
        """The highest energy at absolute zero."""
        return _out(self._E / elementary_charge.value, "eV")

    @property
    def fermi_temperature(self):
        """The Fermi energy as a temperature."""
        return _out(self._E / boltzmann_constant.value, "K")

    @property
    def fermi_velocity(self):
        """The speed of the fastest electrons at absolute zero."""
        return _out(reduced_planck_constant.value * self._k / self._m, "m/s")

    def density_of_states(self, energy=None):
        """How many states there are for each eV and m^3, with both spins. By default at the Fermi energy."""
        E = self._E if energy is None else _in(energy if isinstance(energy, (str, Quantity)) else Quantity(energy, "eV"), "J", "the energy", True)
        return _out(3 * self._n / (2 * self._E) * sqrt(E / self._E) * elementary_charge.value, "1/(eV m^3)")

    def chemical_potential(self, temperature):
        """The energy where a state is half full, at a temperature in K. It falls a little when it gets warm."""
        return self.gas.chemical_potential(temperature).to("eV")

    def heat_capacity_constant(self, electrons=1):
        """gamma: the electrons of a cold metal take up the heat capacity gamma*T. For a mole of atoms with so many free electrons each."""
        return _out(pi() ** 2 * boltzmann_constant.value ** 2 * avogadro_constant.value * _real(electrons, "the electrons") / (2 * self._E), "J/(mol K^2)")

    def pressure(self):
        """The pressure of the electrons at absolute zero, only from Pauli's rule."""
        return _out(2 * self._n * self._E / 5 / 10 ** 9, "GPa")

    def bulk_modulus(self):
        """How hard they are to press together: 5/3 of the pressure.

        >>> f"{SommerfeldMetal('Na').bulk_modulus():.2}"                          # measured: 6.3
        '9.2 GPa'
        """
        return _out(2 * self._n * self._E / 3 / 10 ** 9, "GPa")

    def magnetic_susceptibility(self):
        """How strongly the spins turn into a magnetic field (Pauli), without a unit."""
        return _rounded(vacuum_permeability.value * bohr_magneton.value ** 2 * 3 * self._n / (2 * self._E), 12)

    def mean_free_path(self, time):
        """How far the fast electrons fly in a time, such as that of a `DrudeMetal`.

        >>> f"{SommerfeldMetal('Cu').mean_free_path(DrudeMetal('Cu').time).to('nm'):.3}"
        '42.2 nm'
        """
        return _out(reduced_planck_constant.value * self._k / self._m * _in(time, "s", "the time"), "m")

    @staticmethod
    def lorenz_number():
        """The thermal conductivity divided by the electric one and the temperature, the same for all metals: pi^2/3*(k_B/e)^2.

        >>> f"{SommerfeldMetal.lorenz_number() * 10**8:.4}"                       # times 1e-8
        '2.443 W ohm/K^2'
        """
        return _out(pi() ** 2 / 3 * (boltzmann_constant.value / elementary_charge.value) ** 2, "W ohm/K^2")

    def thermal_conductivity(self, conductivity, temperature):
        """How well heat flows, from the electric conductivity at that temperature, by the law of Wiedemann and Franz.

        >>> f"{SommerfeldMetal('Cu').thermal_conductivity(DrudeMetal('Cu').conductivity(), 273):.3}"      # measured: 385
        '428 W/(m K)'
        """
        return _out(self.lorenz_number().value * _in(conductivity, "S/m", "the conductivity") * _in(temperature, "K", "the temperature"), "W/(m K)")
