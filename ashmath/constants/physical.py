"""Physical constants in SI units (meters, kilograms, seconds, amperes, kelvins, moles).

Measured values are from CODATA 2022, the set that NIST publishes. The masses of the W,
Z and Higgs bosons are from the Particle Data Group (2026), those of astronomy from the
International Astronomical Union (2012 and 2015, B3), the temperature of the sky from
D. Fixsen (2009) and the Hubble constant from the Planck satellite (2018).
"""

from ..core import state
from ..core.functions import pi
from ..core.num import Num
from ..special.lambert_agm import lambertw

__all__ = ["PhysicalConstant", "physical_constants"]       # and every constant, at the end

_ALL = []


class PhysicalConstant:
    """A constant of nature, in SI units.

    Parameters
    ----------
    name : str
        Its name.
    symbol : str
        The symbol books use for it.
    value : number, str or function
        The value.
    uncertainty : number, str or None
        The standard uncertainty. None if the value is exact.
    unit : str
        The unit.
    about : str
        What it is.

    See Also
    --------
    physical_constants : Finds the constants that ashmath has.
    Measurement : Keeps the uncertainty in a calculation.

    Notes
    -----
    You don't need to make these yourself: speed_of_light, electron_mass and many others are ready
    to use. Call one to get it as a Quantity, with its unit. One without a unit, such as
    fine_structure_constant, gives a Num. Print it to see the uncertainty as well.

    ``+ - * / **`` and comparing also work without calling it, and .to converts it. Functions such as
    sqrt need the call: sqrt(speed_of_light()).

    These give only the value. Measurement(electron_mass) keeps the uncertainty through a calculation, and so
    does a constant next to another Measurement.

    .value is the plain number in SI units, for plots, find_root and everything else that can't take
    units. .name, .symbol, .unit and .about say what it is, and .is_exact says if the value is exact by
    definition.

    Examples
    --------
    >>> speed_of_light()
    Quantity('299792458 m/s')
    >>> electron_mass
    <electron_mass: 9.1093837139e-31 +- 2.8e-40 kg>
    >>> electron_mass.value
    9.1093837139e-31
    >>> electron_mass.unit
    'kg'
    >>> electron_mass.is_exact
    False

    The energy of an electron at rest:

    >>> energy = electron_mass * speed_of_light**2
    >>> energy.to("J")
    Quantity('8.187105787968450184130233196e-14 J')
    >>> f"{energy.to('keV'):.6}"
    '510.999 keV'
    """

    def __init__(self, name, symbol, value, uncertainty, unit, about):
        self.name = self.__name__ = name
        self.symbol, self.unit, self.about = symbol, unit, about
        self.__doc__ = f"{about} In {unit}." if unit else about
        self.is_exact = uncertainty is None
        self._value, self._uncertainty = value, uncertainty
        _ALL.append(self)

    @property
    def value(self):
        """The number without its unit, a Num. It is in SI units."""
        return self._work_out(self._value)

    @property
    def _gap(self):
        """The uncertainty as a Num."""
        return Num(0) if self.is_exact else self._work_out(self._uncertainty)

    def _with_unit(self, number):
        if not self.unit:
            return number
        from ..physics.quantities import Quantity         # physics is made from the constants
        return Quantity(number, self.unit)

    def __call__(self):
        return self._with_unit(self.value)

    def uncertainty(self):
        """The standard uncertainty of the constant.

        The true value is about 68% sure to be this close. It is 0 if the constant is exact.

        Returns
        -------
        Quantity or Num
            The uncertainty, in the same unit.

        Examples
        --------
        >>> electron_mass.uncertainty()
        Quantity('2.8e-40 kg')
        """
        return self._with_unit(self._gap)

    def to(self, unit):
        """The constant in another unit.

        Parameters
        ----------
        unit : str
            The new unit.

        Returns
        -------
        Quantity
            The constant in that unit.

        Raises
        ------
        ValueError
            If the unit measures something else, or the constant has no unit.

        Examples
        --------
        >>> f"{proton_mass.to('MeV/c^2'):.6}"
        '938.272 MeV/c^2'
        """
        if not self.unit:
            raise ValueError(f"{self.name} is a plain number, without a unit")
        return self().to(unit)

    # ---- arithmetic: the same as calling it first ----

    def _beside(self, other):
        """This as a Quantity, or as a Measurement if the other number has an uncertainty too."""
        if isinstance(other, state._Uncertain):
            from ..error_propagation.measurement import Measurement
            return Measurement(self)
        return self()

    def __add__(self, other):
        return self._beside(other) + _called(other)

    def __radd__(self, other):
        return other + self._beside(other)

    def __sub__(self, other):
        return self._beside(other) - _called(other)

    def __rsub__(self, other):
        return other - self._beside(other)

    def __mul__(self, other):
        return self._beside(other) * _called(other)

    def __rmul__(self, other):
        return other * self._beside(other)

    def __truediv__(self, other):
        return self._beside(other) / _called(other)

    def __rtruediv__(self, other):
        return other / self._beside(other)

    def __pow__(self, power):
        return self._beside(power) ** _called(power)

    def __rpow__(self, base):
        return base ** self._beside(base)

    def __neg__(self):
        return -self()

    def __pos__(self):
        return self()

    def __abs__(self):
        return abs(self())

    def __lt__(self, other):
        return self() < _called(other)

    def __le__(self, other):
        return self() <= _called(other)

    def __gt__(self, other):
        return self() > _called(other)

    def __ge__(self, other):
        return self() >= _called(other)

    # No __eq__, so that a constant can be in a set. For numbers and Quantities, == is done by them.

    @staticmethod
    def _work_out(value):
        if isinstance(value, str):
            return Num(value)
        if state._proving[0]:
            return value()
        old, tracing = Num.precision, state._tracing[0]
        Num.precision, state._tracing[0] = old + 10, 0       # a number, also in a formula
        try:
            result = value()
        finally:
            Num.precision, state._tracing[0] = old, tracing
        return result + 0

    def __repr__(self):
        value, unit = self.value, f" {self.unit}" if self.unit else ""
        if self.is_exact:
            return f"<{self.name}: {value}{unit}, exactly>" if isinstance(self._value, str) \
                else f"<{self.name}: {value}{unit}>"
        gap = self._gap
        if not isinstance(self._value, str):                 # no more digits than are known
            value = f"{value:.{_digits_known(value, gap)}}"
        return f"<{self.name}: {value} +- {gap:.2}{unit}>"


def _called(x):
    return x() if isinstance(x, PhysicalConstant) else x


def _digits_known(value, gap):
    count, ratio = 2, abs(value) / gap
    while ratio >= 10:
        count, ratio = count + 1, ratio / 10
    return count


def physical_constants(search=""):
    """Find physical constants by a word.

    Parameters
    ----------
    search : str, optional
        What to look for in the names and descriptions. Without it you get all of them.

    Returns
    -------
    list of PhysicalConstant
        The constants that fit. It is empty if there are none.

    See Also
    --------
    PhysicalConstant : What you can do with one.

    Examples
    --------
    >>> physical_constants("boltzmann")
    [<boltzmann_constant: 1.380649e-23 J/K, exactly>, <stefan_boltzmann_constant: 5.6703744191844294539709967318892308758401229702913e-8 W/(m^2 K^4)>]
    >>> len(physical_constants("mass")) > 5
    True
    """
    words = search.lower().replace("_", " ")
    return [c for c in _ALL if words in f"{c.name.replace('_', ' ')} {c.about}".lower()]


def _exact(name, symbol, value, unit, about):
    return PhysicalConstant(name, symbol, value, None, unit, about)


_measured = PhysicalConstant


# ---- exact: those that define the SI units ----

speed_of_light = _exact("speed_of_light", "c", "299792458", "m/s",
                        "The speed of light in empty space.")
planck_constant = _exact("planck_constant", "h", "6.62607015e-34", "J s",
                         "The energy of light divided by its frequency.")
elementary_charge = _exact("elementary_charge", "e", "1.602176634e-19", "C",
                           "The charge of the proton. The electron has minus this.")
boltzmann_constant = _exact("boltzmann_constant", "k", "1.380649e-23", "J/K",
                            "Turns temperature into energy.")
avogadro_constant = _exact("avogadro_constant", "N_A", "6.02214076e23", "1/mol",
                           "How many particles a mole is.")
cesium_frequency = _exact("cesium_frequency", "Delta nu_Cs", "9192631770", "Hz",
                          "The frequency of cesium-133 that defines the second.")
luminous_efficacy = _exact("luminous_efficacy", "K_cd", "683", "lm/W",
                           "How bright one watt of green light (540 THz) is.")

# ---- exact: worked out from those ----

reduced_planck_constant = _exact(
    "reduced_planck_constant", "hbar", lambda: planck_constant.value / (2 * pi()), "J s",
    "The Planck constant divided by 2 pi.")
gas_constant = _exact(
    "gas_constant", "R", lambda: avogadro_constant.value * boltzmann_constant.value, "J/(mol K)",
    "The R in P V = n R T.")
faraday_constant = _exact(
    "faraday_constant", "F", lambda: avogadro_constant.value * elementary_charge.value, "C/mol",
    "The charge of a mole of protons.")
stefan_boltzmann_constant = _exact(
    "stefan_boltzmann_constant", "sigma",
    lambda: 2 * pi() ** 5 * boltzmann_constant.value ** 4
    / (15 * planck_constant.value ** 3 * speed_of_light.value ** 2), "W/(m^2 K^4)",
    "A black body gives off this times its temperature to the 4th power.")
radiation_constant = _exact(
    "radiation_constant", "a", lambda: 4 * stefan_boltzmann_constant.value / speed_of_light.value,
    "J/(m^3 K^4)", "Light at a temperature T has the energy density a T**4.")
first_radiation_constant = _exact(
    "first_radiation_constant", "c_1",
    lambda: 2 * pi() * planck_constant.value * speed_of_light.value ** 2, "W m^2",
    "2 pi h c**2, from Planck's law.")
second_radiation_constant = _exact(
    "second_radiation_constant", "c_2",
    lambda: planck_constant.value * speed_of_light.value / boltzmann_constant.value, "m K",
    "h c/k, from Planck's law.")
wien_wavelength_constant = _exact(
    "wien_wavelength_constant", "b",
    lambda: second_radiation_constant.value / (5 + lambertw(-5 * Num(-5).exp())), "m K",
    "Divided by the temperature of a black body, the wavelength where it is brightest.")
wien_frequency_constant = _exact(
    "wien_frequency_constant", "b'",
    lambda: (3 + lambertw(-3 * Num(-3).exp())) * boltzmann_constant.value / planck_constant.value,
    "Hz/K",
    "Times the temperature of a black body, the frequency where it is brightest.")
magnetic_flux_quantum = _exact(
    "magnetic_flux_quantum", "Phi_0", lambda: planck_constant.value / (2 * elementary_charge.value), "Wb",
    "The magnetic flux through a loop of superconductor is a whole number of these.")
conductance_quantum = _exact(
    "conductance_quantum", "G_0", lambda: 2 * elementary_charge.value ** 2 / planck_constant.value, "S",
    "The conductance of the narrowest wires is a whole number of these.")
josephson_constant = _exact(
    "josephson_constant", "K_J", lambda: 2 * elementary_charge.value / planck_constant.value, "Hz/V",
    "The frequency of a Josephson junction for each volt.")
von_klitzing_constant = _exact(
    "von_klitzing_constant", "R_K", lambda: planck_constant.value / elementary_charge.value ** 2, "ohm",
    "The resistance in the quantum Hall effect, times a whole number.")

# ---- exact: units and standard conditions ----

electronvolt = _exact("electronvolt", "eV", "1.602176634e-19", "J",
                      "The energy an electron gains from one volt.")
calorie = _exact("calorie", "cal", "4.184", "J", "The thermochemical calorie. Food has kilocalories.")
standard_gravity = _exact("standard_gravity", "g", "9.80665", "m/s^2",
                          "The standard acceleration of falling things on Earth.")
standard_atmosphere = _exact("standard_atmosphere", "atm", "101325", "Pa",
                             "The standard pressure of the air at sea level.")
standard_pressure = _exact("standard_pressure", "bar", "100000", "Pa",
                           "One bar, the standard pressure of chemistry.")
zero_celsius = _exact("zero_celsius", "T_0", "273.15", "K", "0 degrees Celsius.")
molar_volume = _exact(
    "molar_volume", "V_m", lambda: gas_constant.value * zero_celsius.value / standard_atmosphere.value,
    "m^3/mol", "The volume of a mole of an ideal gas at 0 degrees Celsius and 1 atm.")
loschmidt_constant = _exact(
    "loschmidt_constant", "n_0", lambda: avogadro_constant.value / molar_volume.value, "1/m^3",
    "How many particles a cubic meter of ideal gas has at 0 degrees Celsius and 1 atm.")
astronomical_unit = _exact("astronomical_unit", "au", "149597870700", "m",
                           "About the distance from Earth to the Sun.")
light_year = _exact("light_year", "ly", "9460730472580800", "m",
                    "How far light goes in a year of 365.25 days.")
parsec = _exact("parsec", "pc", lambda: 648000 * astronomical_unit.value / pi(), "m",
                "The distance where 1 au looks 1 arcsecond wide, 3.26 light years.")

# ---- measured: particles ----

electron_mass = _measured(
    "electron_mass", "m_e", "9.1093837139e-31", "0.0000000028e-31", "kg",
    "The mass of the electron.")
muon_mass = _measured(
    "muon_mass", "m_mu", "1.883531627e-28", "0.000000042e-28", "kg",
    "The mass of the muon.")
tau_mass = _measured(
    "tau_mass", "m_tau", "3.16754e-27", "0.00021e-27", "kg",
    "The mass of the tau lepton.")
proton_mass = _measured(
    "proton_mass", "m_p", "1.67262192595e-27", "0.00000000052e-27", "kg",
    "The mass of the proton.")
neutron_mass = _measured(
    "neutron_mass", "m_n", "1.67492750056e-27", "0.00000000085e-27", "kg",
    "The mass of the neutron.")
deuteron_mass = _measured(
    "deuteron_mass", "m_d", "3.3435837768e-27", "0.0000000010e-27", "kg",
    "The mass of the deuteron, a proton with a neutron.")
triton_mass = _measured(
    "triton_mass", "m_t", "5.0073567512e-27", "0.0000000016e-27", "kg",
    "The mass of the triton, the nucleus of hydrogen-3.")
helion_mass = _measured(
    "helion_mass", "m_h", "5.0064127862e-27", "0.0000000016e-27", "kg",
    "The mass of the helion, the nucleus of helium-3.")
alpha_particle_mass = _measured(
    "alpha_particle_mass", "m_alpha", "6.6446573450e-27", "0.0000000021e-27", "kg",
    "The mass of the alpha particle, the nucleus of helium-4.")
atomic_mass = _measured(
    "atomic_mass", "u", "1.66053906892e-27", "0.00000000052e-27", "kg",
    "The atomic mass unit: 1/12 of the mass of a carbon-12 atom.")
proton_electron_ratio = _measured(
    "proton_electron_ratio", "m_p/m_e", "1836.152673426", "0.000000032", "",
    "How many times heavier the proton is than the electron.")
neutron_electron_ratio = _measured(
    "neutron_electron_ratio", "m_n/m_e", "1838.68366200", "0.00000074", "",
    "How many times heavier the neutron is than the electron.")
muon_electron_ratio = _measured(
    "muon_electron_ratio", "m_mu/m_e", "206.7682827", "0.0000046", "",
    "How many times heavier the muon is than the electron.")
neutron_proton_ratio = _measured(
    "neutron_proton_ratio", "m_n/m_p", "1.00137841946", "0.00000000040", "",
    "How many times heavier the neutron is than the proton.")
proton_radius = _measured(
    "proton_radius", "r_p", "8.4075e-16", "0.0064e-16", "m",
    "The size of the proton (the root mean square radius of its charge).")
deuteron_radius = _measured(
    "deuteron_radius", "r_d", "2.12778e-15", "0.00027e-15", "m",
    "The size of the deuteron (the root mean square radius of its charge).")
alpha_particle_radius = _measured(
    "alpha_particle_radius", "r_alpha", "1.6785e-15", "0.0021e-15", "m",
    "The size of the alpha particle (the root mean square radius of its charge).")
electron_radius = _measured(
    "electron_radius", "r_e", "2.8179403205e-15", "0.0000000013e-15", "m",
    "The classical electron radius.")
thomson_cross_section = _measured(
    "thomson_cross_section", "sigma_e", "6.6524587051e-29", "0.0000000062e-29", "m^2",
    "How large an electron is as a target for light of low energy.")
compton_wavelength = _measured(
    "compton_wavelength", "lambda_C", "2.42631023538e-12", "0.00000000076e-12", "m",
    "The Compton wavelength of the electron, h/(m_e c).")
muon_compton_wavelength = _measured(
    "muon_compton_wavelength", "lambda_C,mu", "1.173444110e-14", "0.000000026e-14", "m",
    "The Compton wavelength of the muon.")
tau_compton_wavelength = _measured(
    "tau_compton_wavelength", "lambda_C,tau", "6.97771e-16", "0.00047e-16", "m",
    "The Compton wavelength of the tau lepton.")
proton_compton_wavelength = _measured(
    "proton_compton_wavelength", "lambda_C,p", "1.32140985360e-15", "0.00000000041e-15", "m",
    "The Compton wavelength of the proton.")
neutron_compton_wavelength = _measured(
    "neutron_compton_wavelength", "lambda_C,n", "1.31959090382e-15", "0.00000000067e-15", "m",
    "The Compton wavelength of the neutron.")
electron_charge_to_mass = _measured(
    "electron_charge_to_mass", "-e/m_e", "-1.75882000838e11", "0.00000000055e11", "C/kg",
    "The electron's charge divided by its mass.")
proton_charge_to_mass = _measured(
    "proton_charge_to_mass", "e/m_p", "9.5788331430e7", "0.0000000030e7", "C/kg",
    "The proton's charge divided by its mass.")

# ---- measured: electromagnetism and atoms ----

vacuum_permittivity = _measured(
    "vacuum_permittivity", "epsilon_0", "8.8541878188e-12", "0.0000000014e-12", "F/m",
    "The electric constant.")
vacuum_permeability = _measured(
    "vacuum_permeability", "mu_0", "1.25663706127e-6", "0.00000000020e-6", "N/A^2",
    "The magnetic constant.")
vacuum_impedance = _measured(
    "vacuum_impedance", "Z_0", "376.730313412", "0.000000059", "ohm",
    "The impedance of empty space.")
fine_structure_constant = _measured(
    "fine_structure_constant", "alpha", "7.2973525643e-3", "0.0000000011e-3", "",
    "The strength of the electromagnetic force, about 1/137.")
rydberg_constant = _measured(
    "rydberg_constant", "R_inf", "10973731.568157", "0.000012", "1/m",
    "1/wavelength of the light that just frees the electron of a hydrogen atom, if its "
    "nucleus were infinitely heavy.")
bohr_radius = _measured(
    "bohr_radius", "a_0", "5.29177210544e-11", "0.00000000082e-11", "m",
    "The usual distance of the electron from the nucleus in a hydrogen atom.")
hartree_energy = _measured(
    "hartree_energy", "E_h", "4.3597447222060e-18", "0.0000000000048e-18", "J",
    "The atomic unit of energy, twice what frees the electron of hydrogen.")
circulation_quantum = _measured(
    "circulation_quantum", "h/(2 m_e)", "3.6369475467e-4", "0.0000000011e-4", "m^2/s",
    "The quantum of circulation.")

# ---- measured: magnetic moments ----

bohr_magneton = _measured(
    "bohr_magneton", "mu_B", "9.2740100657e-24", "0.0000000029e-24", "J/T",
    "The natural unit of the electron's magnetic moment.")
nuclear_magneton = _measured(
    "nuclear_magneton", "mu_N", "5.0507837393e-27", "0.0000000016e-27", "J/T",
    "The natural unit of the magnetic moments of nuclei.")
electron_magnetic_moment = _measured(
    "electron_magnetic_moment", "mu_e", "-9.2847646917e-24", "0.0000000029e-24", "J/T",
    "The magnetic moment of the electron.")
muon_magnetic_moment = _measured(
    "muon_magnetic_moment", "mu_mu", "-4.49044830e-26", "0.00000010e-26", "J/T",
    "The magnetic moment of the muon.")
proton_magnetic_moment = _measured(
    "proton_magnetic_moment", "mu_p", "1.41060679545e-26", "0.00000000060e-26", "J/T",
    "The magnetic moment of the proton.")
neutron_magnetic_moment = _measured(
    "neutron_magnetic_moment", "mu_n", "-9.6623653e-27", "0.0000023e-27", "J/T",
    "The magnetic moment of the neutron.")
deuteron_magnetic_moment = _measured(
    "deuteron_magnetic_moment", "mu_d", "4.330735087e-27", "0.000000011e-27", "J/T",
    "The magnetic moment of the deuteron.")
triton_magnetic_moment = _measured(
    "triton_magnetic_moment", "mu_t", "1.5046095178e-26", "0.0000000030e-26", "J/T",
    "The magnetic moment of the triton.")
helion_magnetic_moment = _measured(
    "helion_magnetic_moment", "mu_h", "-1.07461755198e-26", "0.00000000093e-26", "J/T",
    "The magnetic moment of the helion.")
electron_g_factor = _measured(
    "electron_g_factor", "g_e", "-2.00231930436092", "0.00000000000036", "",
    "The g factor of the electron.")
muon_g_factor = _measured(
    "muon_g_factor", "g_mu", "-2.00233184123", "0.00000000082", "",
    "The g factor of the muon.")
proton_g_factor = _measured(
    "proton_g_factor", "g_p", "5.5856946893", "0.0000000016", "",
    "The g factor of the proton.")
neutron_g_factor = _measured(
    "neutron_g_factor", "g_n", "-3.82608552", "0.00000090", "",
    "The g factor of the neutron.")
electron_moment_anomaly = _measured(
    "electron_moment_anomaly", "a_e", "1.15965218046e-3", "0.00000000018e-3", "",
    "How far the electron's g factor is from 2: |g|/2 - 1.")
muon_moment_anomaly = _measured(
    "muon_moment_anomaly", "a_mu", "1.16592062e-3", "0.00000041e-3", "",
    "How far the muon's g factor is from 2: |g|/2 - 1.")
electron_gyromagnetic_ratio = _measured(
    "electron_gyromagnetic_ratio", "gamma_e", "1.76085962784e11", "0.00000000055e11", "1/(s T)",
    "The gyromagnetic ratio of the electron.")
proton_gyromagnetic_ratio = _measured(
    "proton_gyromagnetic_ratio", "gamma_p", "2.6752218708e8", "0.0000000011e8", "1/(s T)",
    "The gyromagnetic ratio of the proton, used in MRI.")
neutron_gyromagnetic_ratio = _measured(
    "neutron_gyromagnetic_ratio", "gamma_n", "1.83247174e8", "0.00000043e8", "1/(s T)",
    "The gyromagnetic ratio of the neutron.")

# ---- measured: gravity and the Planck units ----

gravitational_constant = _measured(
    "gravitational_constant", "G", "6.67430e-11", "0.00015e-11", "m^3/(kg s^2)",
    "Newton's constant of gravitation.")
planck_length = _measured(
    "planck_length", "l_P", "1.616255e-35", "0.000018e-35", "m",
    "The Planck length, sqrt(hbar G/c**3).")
planck_mass = _measured(
    "planck_mass", "m_P", "2.176434e-8", "0.000024e-8", "kg",
    "The Planck mass, sqrt(hbar c/G).")
planck_time = _measured(
    "planck_time", "t_P", "5.391247e-44", "0.000060e-44", "s",
    "The Planck time, sqrt(hbar G/c**5).")
planck_temperature = _measured(
    "planck_temperature", "T_P", "1.416784e32", "0.000016e32", "K",
    "The Planck temperature, sqrt(hbar c**5/G)/k.")

# ---- measured: chemistry ----

molar_mass_constant = _measured(
    "molar_mass_constant", "M_u", "1.00000000105e-3", "0.00000000031e-3", "kg/mol",
    "The mass of a mole of atomic mass units, almost exactly 1 g/mol.")

# ---- measured: the weak force ----

weak_mixing_angle = _measured(
    "weak_mixing_angle", "sin(theta_W)**2", "0.22305", "0.00023", "",
    "The square of the sine of the weak mixing angle, 1 - (m_W/m_Z)**2.")
fermi_constant = _measured(
    "fermi_constant", "G_F/(hbar c)**3", lambda: Num("1.1663787e-5") / (10 ** 9 * electronvolt.value) ** 2,
    lambda: Num("0.0000006e-5") / (10 ** 9 * electronvolt.value) ** 2, "1/J^2",
    "The strength of the weak force, 1.1663787e-5 GeV^-2.")


def _from_gev(gev):
    """A mass given as an energy in GeV, in kg."""
    return lambda: Num(gev) * 10 ** 9 * electronvolt.value / speed_of_light.value ** 2


w_boson_mass = _measured(
    "w_boson_mass", "m_W", _from_gev("80.3625"), _from_gev("0.0077"), "kg",
    "The mass of the W boson, 80.3625 GeV/c**2.")
z_boson_mass = _measured(
    "z_boson_mass", "m_Z", _from_gev("91.1879"), _from_gev("0.0020"), "kg",
    "The mass of the Z boson, 91.1879 GeV/c**2.")
higgs_boson_mass = _measured(
    "higgs_boson_mass", "m_H", _from_gev("125.13"), _from_gev("0.11"), "kg",
    "The mass of the Higgs boson, 125.13 GeV/c**2.")

# ---- astronomy ----
# G times the mass of a planet is known far better than its mass, so the
# uncertainty of these masses is that of G.


def _mass(gm):
    return (lambda: Num(gm) / gravitational_constant.value,
            lambda: Num(gm) / gravitational_constant.value ** 2 * gravitational_constant._gap)


solar_mass = _measured("solar_mass", "M_sun", *_mass("1.3271244e20"), "kg", "The mass of the Sun.")
earth_mass = _measured("earth_mass", "M_earth", *_mass("3.986004e14"), "kg", "The mass of the Earth.")
jupiter_mass = _measured("jupiter_mass", "M_jup", *_mass("1.2668653e17"), "kg", "The mass of Jupiter.")
solar_radius = _exact("solar_radius", "R_sun", "6.957e8", "m",
                      "The radius of the Sun, as a round number agreed on for comparing stars.")
solar_luminosity = _exact("solar_luminosity", "L_sun", "3.828e26", "W",
                          "The power of the Sun's light, as a round number agreed on for comparing stars.")
solar_temperature = _exact("solar_temperature", "T_sun", "5772", "K",
                           "The temperature of the Sun's surface, as an agreed round number.")
earth_radius = _exact("earth_radius", "R_earth", "6.3781e6", "m",
                      "The radius of the Earth at the equator, as an agreed round number.")
jupiter_radius = _exact("jupiter_radius", "R_jup", "7.1492e7", "m",
                        "The radius of Jupiter at the equator, as an agreed round number.")
sky_temperature = _measured("sky_temperature", "T_CMB", "2.7255", "0.0006", "K",
                            "The temperature of the cosmic microwave background.")
hubble_constant = _measured(
    "hubble_constant", "H_0", lambda: Num("67.4") / (1000 * parsec.value),
    lambda: Num("0.5") / (1000 * parsec.value), "1/s",
    "How fast the universe expands, 67.4 km/s per megaparsec. Measurements that use "
    "supernovas give about 73.")

__all__ += [_c.name for _c in _ALL]
