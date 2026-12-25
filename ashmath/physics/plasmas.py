"""Plasmas: their lengths, frequencies and waves, how charges drift, and how fast nuclei fuse."""

from ..calculus.derivatives import partial
from ..calculus.roots import polyroots
from ..constants.physical import (
    PhysicalConstant, alpha_particle_mass, atomic_mass, boltzmann_constant, deuteron_mass,
    electron_mass, elementary_charge, helion_mass, proton_mass, speed_of_light, triton_mass,
    vacuum_permeability, vacuum_permittivity)
from ..core.functions import cos, exp, ln, pi, sin, sqrt
from ..core.num import I, Num
from ..core.vector import Vector, cross, dot
from ..special.error_functions import erfc
from .electromagnetism import ElectromagneticField
from .given import to_si, to_si_vector
from .given_exactly import angle, exact, in_unit, positive
from .quantities import Quantity

__all__ = ["Plasma", "plasma_dispersion_function", "guiding_center", "GuidingCenter",
           "fusion_reactivity"]

_IONS = {                  # the mass in kg, and the charge number
    "hydrogen": (lambda: proton_mass.value, 1), "deuterium": (lambda: deuteron_mass.value, 1),
    "tritium": (lambda: triton_mass.value, 1),
    "deuterium-tritium": (lambda: (deuteron_mass.value + triton_mass.value)/2, 1),
    "helium-3": (lambda: helion_mass.value, 2), "helium": (lambda: alpha_particle_mass.value, 2),
    "neon": (lambda: Num("20.1797")*atomic_mass.value - electron_mass.value, 1),
    "argon": (lambda: Num("39.948")*atomic_mass.value - electron_mass.value, 1),
    "xenon": (lambda: Num("131.293")*atomic_mass.value - electron_mass.value, 1)}
_SHORT = {"h": "hydrogen", "p": "hydrogen", "proton": "hydrogen", "d": "deuterium", "t": "tritium",
          "d-t": "deuterium-tritium", "dt": "deuterium-tritium", "he-3": "helium-3", "he3": "helium-3",
          "he": "helium", "alpha": "helium", "ne": "neon", "ar": "argon", "xe": "xenon"}


@exact
def _temperature(given, what="the temperature"):
    """A temperature in K, from one or from an energy such as 10 keV."""
    if isinstance(given, str):
        try:
            given = Num(given)
        except ValueError:
            given = Quantity(given)
    if isinstance(given, PhysicalConstant):
        given = given()
    if isinstance(given, Quantity) and given.dimension == Quantity("1 J").dimension:
        kelvins = given.to("J").value/boltzmann_constant.value
    else:
        kelvins = given.to("K").value if isinstance(given, Quantity) and given.dimension == "temperature" \
            else in_unit(given, "K", what)
    if not kelvins > 0:
        raise ValueError(f"{what} must be above 0")
    return kelvins


def _quantity(unit):
    """A property that works out a number in SI units with more digits, and gives it this unit."""
    def make(f):
        value = exact(f)

        def read(self):
            return Quantity(value(self), unit)
        return property(read, doc=f.__doc__)
    return make


class Plasma:
    """A plasma of electrons and one kind of ions, maybe in a magnetic field.

    Parameters
    ----------
    density : str, Quantity or number
        How many electrons there are per volume. A plain number is in 1/m^3.
    temperature : str, Quantity or number
        The temperature of the electrons, like "10 keV" or "1e6 K". A plain number is in K.
    field : str, Quantity or number, optional
        The magnetic field. A plain number is in T.
    ion : str, Quantity, PhysicalConstant or number, optional
        "hydrogen", "deuterium", "tritium", "deuterium-tritium", "helium-3", "helium", "neon", "argon"
        or "xenon", or the mass of an ion. A plain number is in kg.
    charge : int, optional
        How many elementary charges each ion has. Without it, that is 1, or 2 for helium.
    ion_temperature : str, Quantity or number, optional
        The temperature of the ions. Without it, that is the one of the electrons.

    Raises
    ------
    ValueError
        If something isn't above 0, a unit doesn't fit, or the ion isn't known.

    See Also
    --------
    guiding_center : How one charge drifts.
    MagnetizedFluid : The same plasma as a fluid that conducts.
    fusion_reactivity : How fast nuclei fuse.
    physics_equations : Has the topics "plasmas", "plasma waves", "particle drifts" and "fusion".

    Notes
    -----
    Frequencies are angular ones, in rad/s. Divide by 2*pi for Hz. A thermal speed is sqrt(k_B*T/m).

    The properties are those of an ideal plasma without relativity, where many electrons are in a Debye
    ball. .coulomb_logarithm is from the NRL Plasma Formulary, and collisions follow from it.

    Examples
    --------
    >>> tokamak = Plasma("1e20 1/m^3", "10 keV", "5 T", ion="deuterium-tritium")
    >>> f"{tokamak.debye_length.to('um'):.4}, {tokamak.beta:.3}"
    '74.34 um, 0.0322'
    >>> f"{tokamak.electron_gyroradius.to('um'):.4}, {tokamak.ion_gyroradius.to('mm'):.4}"
    '47.69 um, 3.229 mm'

    Radio waves below about 9 MHz come back from the ionosphere:

    >>> sky = Plasma("1e12 1/m^3", "1000 K")
    >>> f"{(sky.plasma_frequency.value/(2*pi())):.4}"
    '8979000'
    """

    def __init__(self, density, temperature, field=0, ion="hydrogen", charge=None, ion_temperature=None):
        self._n = positive(density, "1/m^3", "the density")
        self._T = _temperature(temperature)
        self._Ti = self._T if ion_temperature is None else _temperature(ion_temperature, "the ion temperature")
        self._B = in_unit(field, "T", "the field")
        if self._B < 0:
            raise ValueError("the field is its strength, so it can't be below 0")
        self._name, usual = "ions", 1
        self._mass = None
        if isinstance(ion, str):
            name = ion.lower().strip().replace(" ", "-")
            name = _SHORT.get(name, name)
            if name in _IONS:
                (self._mass, usual), self._name = _IONS[name], name
            elif not any(c.isdigit() for c in name):
                raise ValueError(f"{ion!r} isn't known. Give its mass, or one of {', '.join(_IONS)}")
        if self._mass is None:
            mass = positive(ion, "kg", "the mass of an ion")
            self._mass = lambda: mass
        self._Z = Num(usual if charge is None else charge)
        if not self._Z.is_integer() or self._Z < 1:
            raise ValueError("the charge must be a whole number above 0")

    def __repr__(self):
        eV = self._T*boltzmann_constant.value/elementary_charge.value
        text = f"<Plasma of {self._name}: n = {self._n:.4}/m^3, T = {eV:.4} eV"
        return text + (f", B = {self._B:.4} T>" if self._B else ">")

    # ---- what was given ----

    @property
    def density(self):
        """Electrons per volume."""
        return Quantity(self._n, "1/m^3")

    @property
    @exact
    def ion_density(self):
        """Ions per volume, so that all charges together are 0."""
        return Quantity(self._n/self._Z, "1/m^3")

    @property
    def temperature(self):
        """The temperature of the electrons."""
        return Quantity(self._T, "K")

    @property
    def ion_temperature(self):
        """The temperature of the ions."""
        return Quantity(self._Ti, "K")

    @property
    def field(self):
        """The magnetic field."""
        return Quantity(self._B, "T")

    @property
    def ion_mass(self):
        """The mass of an ion."""
        return Quantity(self._mass(), "kg")

    @_quantity("kg/m^3")
    def mass_density(self):
        """The mass per volume."""
        return self._n*(self._mass()/self._Z + electron_mass.value)

    def _need_field(self):
        if not self._B:
            raise ValueError('this needs a magnetic field, like Plasma("1e20 1/m^3", "1 keV", "5 T")')

    # ---- lengths and speeds ----

    def _heat(self):
        return boltzmann_constant.value*self._T

    def _ion_heat(self):
        return boltzmann_constant.value*self._Ti

    @_quantity("m")
    def debye_length(self):
        """How far a charge is felt, counting only the electrons."""
        return sqrt(vacuum_permittivity.value*self._heat()/self._n)/elementary_charge.value

    @_quantity("m")
    def total_debye_length(self):
        """How far a charge is felt, if the ions also have time to move."""
        return sqrt(vacuum_permittivity.value/(self._n/self._heat() + self._n*self._Z/self._ion_heat()))\
            / elementary_charge.value

    @property
    @exact
    def debye_number(self):
        """The electrons in a ball with the radius of a Debye length. It must be large."""
        return 4*pi()*self._n*self.debye_length.value**3/3

    @_quantity("m/s")
    def electron_thermal_speed(self):
        """sqrt(k_B*T/m) of the electrons."""
        return sqrt(self._heat()/electron_mass.value)

    @_quantity("m/s")
    def ion_thermal_speed(self):
        """sqrt(k_B*T/m) of the ions."""
        return sqrt(self._ion_heat()/self._mass())

    @_quantity("m/s")
    def sound_speed(self):
        """The speed of long ion waves, sqrt((Z*k_B*T + 3*k_B*T_i)/m)."""
        return sqrt((self._Z*self._heat() + 3*self._ion_heat())/self._mass())

    @_quantity("m/s")
    def alfven_speed(self):
        """The speed of waves along the magnetic field."""
        return self._B/sqrt(vacuum_permeability.value*self.mass_density.value)

    @_quantity("m")
    def electron_inertial_length(self):
        """c divided by the plasma frequency: how far light goes into the plasma."""
        return speed_of_light.value/self.plasma_frequency.value

    @_quantity("m")
    def ion_inertial_length(self):
        """c divided by the plasma frequency of the ions."""
        return speed_of_light.value/self.ion_plasma_frequency.value

    @_quantity("m")
    def electron_gyroradius(self):
        """The circles of the electrons around the field, at their thermal speed."""
        self._need_field()
        return self.electron_thermal_speed.value/self._turns()[0]

    @_quantity("m")
    def ion_gyroradius(self):
        """The circles of the ions around the field, at their thermal speed."""
        self._need_field()
        return self.ion_thermal_speed.value/self._turns()[1]

    # ---- frequencies ----

    def _swings(self):
        """The squares of the plasma frequencies of electrons and ions."""
        shared = self._n*elementary_charge.value**2/vacuum_permittivity.value
        return shared/electron_mass.value, shared*self._Z/self._mass()

    def _turns(self):
        """The cyclotron frequencies of electrons and ions, both above 0."""
        force = elementary_charge.value*self._B
        return force/electron_mass.value, self._Z*force/self._mass()

    @_quantity("rad/s")
    def plasma_frequency(self):
        """How fast the electrons swing against the ions."""
        return sqrt(self._swings()[0])

    @_quantity("rad/s")
    def ion_plasma_frequency(self):
        """The same for the ions."""
        return sqrt(self._swings()[1])

    @_quantity("rad/s")
    def electron_gyrofrequency(self):
        """How fast the electrons go around the field."""
        return self._turns()[0]

    @_quantity("rad/s")
    def ion_gyrofrequency(self):
        """How fast the ions go around the field."""
        return self._turns()[1]

    # ---- pressure and collisions ----

    @_quantity("Pa")
    def pressure(self):
        """The pressure of electrons and ions together."""
        return self._n*self._heat() + self._n/self._Z*self._ion_heat()

    @property
    @exact
    def beta(self):
        """The pressure divided by that of the magnetic field."""
        self._need_field()
        return self.pressure.value*2*vacuum_permeability.value/self._B**2

    @property
    @exact
    def coulomb_logarithm(self):
        """How much weak collisions of electrons with ions count, from the NRL Plasma Formulary."""
        T = self._heat()/elementary_charge.value
        root = ln(self._n/10**6)/2
        found = 23 - root - ln(self._Z) + Num(3)/2*ln(T) if T < 10*self._Z**2 else 24 - root + ln(T)
        if found < 1:
            raise ValueError("this plasma is too dense or too cold: its Coulomb logarithm is below 1")
        return found

    @_quantity("1/s")
    def collision_frequency(self):
        """How often ions turn an electron around."""
        return (sqrt(Num(2))*self._n*self._Z*elementary_charge.value**4*self.coulomb_logarithm
                / (12*pi()*sqrt(pi())*vacuum_permittivity.value**2*sqrt(electron_mass.value)
                   * self._heat()*sqrt(self._heat())))

    @_quantity("m")
    def mean_free_path(self):
        """How far an electron gets at its thermal speed between two collisions."""
        return self.electron_thermal_speed.value/self.collision_frequency.value

    @_quantity("ohm m")
    def resistivity(self):
        """Spitzer's resistivity across the magnetic field. Along it, it is about half as large."""
        return electron_mass.value*self.collision_frequency.value/(self._n*elementary_charge.value**2)

    # ---- waves ----

    def _stix(self, w):
        """S, D and P of Stix for an angular frequency."""
        S, D, P = Num(1), Num(0), Num(1)
        for swing, turn in zip(self._swings(), (-self._turns()[0], self._turns()[1])):
            if w == abs(turn):
                raise ValueError("this is a cyclotron frequency, where the waves have no refractive index")
            S = S - swing/(w*w - turn*turn)
            D = D + turn*swing/(w*(w*w - turn*turn))
            P = P - swing/(w*w)
        return S, D, P

    @exact
    def refractive_index(self, frequency, direction=0, mode=None):
        """The refractive indices of waves in this plasma, if it were cold.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency. A plain number is in Hz, and one in rad/s is an angular frequency.
        direction : number or str, optional
            The angle between the wave and the magnetic field, in degrees.
        mode : {"R", "L", "O", "X"}, optional
            Only one of the waves: right- and left-handed along the field, or ordinary and
            extraordinary across it. Then the direction doesn't matter.

        Returns
        -------
        list of Num, or Num
            Two of them, or the one of the mode. If it is imaginary, the wave can't go there and fades.

        Raises
        ------
        ValueError
            If the frequency is a cyclotron frequency, or there is no such mode.

        Examples
        --------
        >>> plasma = Plasma("1e19 1/m^3", "1 keV", "1 T")
        >>> f"{plasma.refractive_index('60 GHz', mode='O'):.6}"
        '0.880877'
        >>> plasma.refractive_index("20 GHz", mode="O").real       # it doesn't get in
        Num('0')
        """
        S, D, P = self._stix(self._angular(frequency))
        R, L = S + D, S - D
        if mode is not None:
            if mode.upper() not in ("R", "L", "O", "X"):
                raise ValueError('the modes are "R", "L", "O" and "X"')
            return sqrt({"R": R, "L": L, "O": P, "X": R*L/S if S else Num(0)}[mode.upper()])
        turn = angle(direction)
        across, along = sin(turn)**2, cos(turn)**2
        a, b, c = S*across + P*along, R*L*across + P*S*(1 + along), P*R*L
        # b**2 - 4*a*c, written so that it can't come out below 0
        root = sqrt((R*L - P*S)**2*across**2 + 4*P*P*D*D*along)
        if not a:
            return [sqrt(c/b)]
        big = (b + root)/2 if b >= 0 else (b - root)/2
        return sorted((sqrt(x) for x in (big/a, c/big if big else Num(0))), key=lambda x: (x*x).real)

    def _angular(self, frequency):
        if isinstance(frequency, str):
            frequency = Quantity(frequency)
        if isinstance(frequency, Quantity) and "rad" in frequency.unit:
            return positive(frequency, "rad/s", "the frequency")
        return 2*pi()*positive(frequency, "Hz", "the frequency")

    @property
    @exact
    def cutoffs(self):
        """The angular frequencies where waves turn back, a dict with "R", "L" and "O"."""
        total = sum(self._swings())
        electrons, ions = self._turns()
        found = {}
        for name, half in (("R", (electrons - ions)/2), ("L", (ions - electrons)/2)):
            found[name] = Quantity(half + sqrt(half*half + total + electrons*ions), "rad/s")
        return {**found, "O": Quantity(sqrt(total), "rad/s")}

    @exact
    def resonances(self, direction=90):
        """The angular frequencies where the refractive index is infinite and the plasma takes up waves.

        Parameters
        ----------
        direction : number or str, optional
            The angle between the wave and the magnetic field, in degrees.

        Returns
        -------
        list of Quantity
            The highest first. Across the field they are the upper and the lower hybrid frequency.

        Examples
        --------
        >>> plasma = Plasma("1e19 1/m^3", "1 keV", "1 T")
        >>> [f"{(w/(2*pi())).to('Hz'):.4}" for w in plasma.resonances()]
        ['39870000000 Hz', '465400000 Hz']
        """
        turn = angle(direction)
        across, along = sin(turn)**2, cos(turn)**2
        first, second = self._swings()
        size = first + self._turns()[0]**2                  # so that the numbers are about 1
        p, q = first/size, second/size
        e, i = (t*t/size for t in self._turns())
        # S*across + P*along, times x*(x - e)*(x - i), with x the square of the frequency
        c = [Num(1), -(e + i) - p - q,
             e*i + across*(p*i + q*e) + along*(p + q)*(e + i), -along*(p + q)*e*i]
        while c and abs(c[-1]) < Num(10)**(5 - Num.precision):
            c.pop()
        found = [x.real for x in polyroots(c)] if len(c) > 1 else []
        return [Quantity(sqrt(x*size), "rad/s") for x in sorted(found, reverse=True) if x > 0]

    @exact
    def electron_wave(self, wave_number):
        """A wave of the electrons, with Landau damping: it fades although nothing collides.

        Parameters
        ----------
        wave_number : str, Quantity or number
            2*pi divided by the wavelength. A plain number is in rad/m.

        Returns
        -------
        tuple of Quantity
            The angular frequency, and how fast the wave fades: like exp(-rate*t).

        Raises
        ------
        ValueError
            If the wavelength is so short that there is no such wave anymore, from k*debye_length = 2.

        Notes
        -----
        It solves 1 + (1 + z*Z(z))/(k*debye_length)**2 = 0 for the electrons, with the ions at rest and
        no magnetic field, or along it.

        Examples
        --------
        >>> plasma = Plasma("1e18 1/m^3", "100 eV")
        >>> w, rate = plasma.electron_wave(0.5/plasma.debye_length)
        >>> f"{w/plasma.plasma_frequency:.6}, {rate/plasma.plasma_frequency:.6}"
        '1.41566, 0.153359'
        """
        k = positive(wave_number, "rad/m", "the wave number")*self.debye_length.value
        if k > Num("2.000001"):
            raise ValueError("this wave is shorter than about 3 Debye lengths, so it fades at once")
        if k < Num("0.05"):                                # the damping is far below all digits
            found, here = sqrt(1 + 3*k*k) + Num(0), k
        else:
            here = min(k, Num("0.3"))
            found = sqrt(1 + 3*here*here) - I*sqrt(pi()/8)/here**3*exp(-1/(2*here*here) - Num(3)/2)
        old = Num.precision
        while True:                                          # from long waves to shorter ones
            Num.precision = old if here == k else 15
            z = found/(sqrt(Num(2))*here)
            for _ in range(60):
                value = plasma_dispersion_function(z)
                left = here*here + 1 + z*value
                step = left/(value - 2*z*(1 + z*value))
                z = z - step
                if abs(step) <= abs(z)*Num(10)**(2 - Num.precision):
                    break
            found = z*sqrt(Num(2))*here
            if here == k:
                break
            here = min(k, here*Num("1.15"))
        Num.precision = old
        swing = self.plasma_frequency.value
        return Quantity(found.real*swing, "rad/s"), Quantity(-found.imag*swing, "1/s")


@exact
def plasma_dispersion_function(z):
    """The plasma dispersion function of Fried and Conte, which describes waves in a hot plasma.

    Parameters
    ----------
    z : number
        Where. It can be complex.

    Returns
    -------
    Num
        Z(z) = i*sqrt(pi)*exp(-z**2)*erfc(-i*z).

    See Also
    --------
    Plasma.electron_wave : Uses it.
    erfc, dawson : Its relatives.

    Notes
    -----
    Above the real axis it is the integral of exp(-t**2)/(t - z)/sqrt(pi) over all real t. Its derivative
    is -2*(1 + z*Z(z)).

    Examples
    --------
    >>> plasma_dispersion_function(0) == I*sqrt(pi())
    True
    >>> f"{plasma_dispersion_function(1):.6}"
    '-1.07616 + 0.652049i'
    """
    z = Num(z)
    return I*sqrt(pi())*exp(-z*z)*erfc(-I*z)


# ---------------------------------------------------------------------------
# One charge
# ---------------------------------------------------------------------------

class GuidingCenter:
    """How a charge circles and drifts. guiding_center makes one.

    See Also
    --------
    guiding_center : Works it out from a field.

    Notes
    -----
    .center is the middle of the circle, .gyroradius its radius, .gyrofrequency the angular frequency and
    .magnetic_moment stays the same where the field changes slowly. .parallel_velocity is along the field.

    .drifts has the parts "electric", "gradient" and "curvature", .drift is their sum, and .mirror_force is
    the force along the field that pushes charges out of where it is strong.

    Examples
    --------
    >>> field = ElectromagneticField(lambda x, y, z: Vector(5, 0, 0), lambda x, y, z: Vector(0, 0, 2))
    >>> guiding_center(field, elementary_charge, proton_mass, [0, 0, 0], [0, 0, 0]).drift
    Quantity(Vector(0, -2.5, 0), 'm/s')
    """

    def __init__(self, **found):
        self.__dict__.update(found)

    def _rounded(self):
        return self

    def __repr__(self):
        return (f"<GuidingCenter: radius {self.gyroradius:.4}, frequency {self.gyrofrequency:.4}, "
                f"drift {abs(self.drift):.4}>")


@exact
def guiding_center(field, charge, mass, place, velocity, time=0):
    """How a charge circles around the magnetic field, and where its circles drift.

    Parameters
    ----------
    field : ElectromagneticField
        The field.
    charge : str, Quantity, PhysicalConstant or number
        The charge, in C.
    mass : str, Quantity, PhysicalConstant or number
        Its mass, in kg.
    place, velocity : list or Quantity
        Where it is, in m, and its velocity, in m/s.
    time : str, Quantity or number, optional
        When, in s.

    Returns
    -------
    GuidingCenter
        The circle and its drifts.

    Raises
    ------
    ValueError
        If there is no magnetic field at this place.

    See Also
    --------
    ElectromagneticField.motion : The whole way, without the approximation.
    physics_equations : Has the topic "particle drifts".

    Notes
    -----
    This holds if the field changes little over one circle, and for speeds far below c.

    Examples
    --------
    A proton next to a wire, where the field gets weaker further out:

    >>> wire = ElectromagneticField(0, lambda x, y, z: Vector(-y, x, 0)/(x**2 + y**2))
    >>> proton = guiding_center(wire, elementary_charge, proton_mass, [1, 0, 0], ["3e5 m/s", 0, "1e5 m/s"])
    >>> f"{proton.gyroradius.to('mm'):.4}"
    '3.301 mm'
    >>> proton.drifts["curvature"].value
    Vector(0, 0, 0)
    >>> f"{proton.drifts['gradient'].value[2]:.4}"
    '522'
    """
    if not isinstance(field, ElectromagneticField):
        raise TypeError("the field must be an ElectromagneticField")
    q, m = to_si(charge, "C", "the charge"), to_si(mass, "kg", "the mass", above=0)
    if not q:
        raise ValueError("something without a charge goes straight on")
    r, v = to_si_vector(place, "m", "the place"), to_si_vector(velocity, "m/s", "the velocity")
    x = [*r, to_si(time, "s", "the time")]
    E, B = field.E(*x), field.B(*x)
    size = abs(B)
    if not size:
        raise ValueError("there is no magnetic field at this place")
    b = B/size
    slopes = [[partial(field.B[i], k)(*x) for k in range(3)] for i in range(3)]
    grows = Vector([sum(b[i]*slopes[i][k] for i in range(3)) for k in range(3)])        # gradient of |B|
    along = Vector([sum(b[k]*slopes[i][k] for k in range(3)) for i in range(3)])        # of B, along itself
    bend = (along - b*dot(b, along))/size
    electric = cross(E, B)/size**2
    parallel = dot(v, b)
    around = v - b*parallel - electric
    speed2 = dot(around, around)
    moment = m*speed2/(2*size)
    drifts = {"electric": electric, "gradient": cross(B, grows)*(moment/(q*size**2)),
              "curvature": cross(B, bend)*(m*parallel**2/(q*size**2))}
    total = drifts["electric"] + drifts["gradient"] + drifts["curvature"]
    return GuidingCenter(
        center=Quantity(_plain(r + cross(around, b)*(m/(q*size))), "m"),
        gyroradius=Quantity(m*sqrt(speed2)/(abs(q)*size) + 0, "m"),
        gyrofrequency=Quantity(abs(q)*size/m, "rad/s"), magnetic_moment=Quantity(moment, "J/T"),
        parallel_velocity=Quantity(parallel, "m/s"),
        drifts={name: Quantity(_plain(d), "m/s") for name, d in drifts.items()},
        drift=Quantity(_plain(total), "m/s"),
        mirror_force=Quantity(-moment*dot(b, grows), "N"))


def _plain(v):
    """A vector without the tiny numbers that rounding leaves in it."""
    tiny = max(abs(c) for c in v)*Num(10)**(12 - Num.precision)
    return Vector([c if abs(c) > tiny else Num(0) for c in v])


# ---------------------------------------------------------------------------
# Fusion
# ---------------------------------------------------------------------------

# Bosch and Hale, Nuclear Fusion 32, 611 (1992), table VII: from and to which keV, B_G, m c^2 in keV, C1 ... C7
_REACTIONS = {
    "d-t": ("0.2", "100", "34.3827", "1124656", "1.17302e-9", "1.51361e-2", "7.51886e-2", "4.60643e-3",
            "1.35000e-2", "-1.06750e-4", "1.36600e-5"),
    "d-he3": ("0.5", "100", "68.7508", "1124572", "5.51036e-10", "6.41918e-3", "-2.02896e-3", "-1.91080e-5",
              "1.35776e-4", "0", "0"),
    "d-d to t": ("0.2", "100", "31.3970", "937814", "5.65718e-12", "3.41267e-3", "1.99167e-3", "0",
                 "1.05060e-5", "0", "0"),
    "d-d to he3": ("0.2", "100", "31.3970", "937814", "5.43360e-12", "5.85778e-3", "7.68222e-3", "0",
                   "-2.96400e-6", "0", "0")}


@exact
def fusion_reactivity(reaction, temperature):
    """How fast nuclei fuse in a hot gas: the average of the cross section times the speed.

    Parameters
    ----------
    reaction : str
        "D-T", "D-He3", "D-D to T" (and a proton), "D-D to He3" (and a neutron), or "D-D" for both.
    temperature : str, Quantity or number
        The temperature of the nuclei, like "10 keV". A plain number is in K.

    Returns
    -------
    Quantity
        In m^3/s. Times both densities it is the number of reactions per volume and time. For D-D, divide
        that by 2, because the nuclei are the same.

    Raises
    ------
    ValueError
        If the reaction isn't known, or the temperature isn't from 0.2 to 100 keV (from 0.5 keV for D-He3).

    See Also
    --------
    Plasma : What the hot gas is like.
    physics_equation : Has the "fusion power density" and the "lawson criterion".

    Notes
    -----
    These are the fits of Bosch and Hale (1992), which are right to about 0.3 %, or 2.5 % for D-He3.

    Examples
    --------
    >>> f"{fusion_reactivity('D-T', '10 keV'):.4}"
    '1.136e-22 m^3/s'
    >>> rate = fusion_reactivity("D-T", "15 keV")
    >>> half = "5e19 1/m^3"
    >>> f"{physics_equation('fusion power density')(n_1=half, n_2=half, rate=rate, E_f='17.59 MeV').to('MW/m^3'):.3}"
    '1.93 MW/m^3'
    """
    name = " ".join(str(reaction).lower().replace("+", "-").replace("he-3", "he3").replace("3he", "he3").split())
    name = {"dt": "d-t", "t-d": "d-t", "dhe3": "d-he3", "he3-d": "d-he3", "dd": "d-d"}.get(name, name)
    if name == "d-d":
        return fusion_reactivity("d-d to t", temperature) + fusion_reactivity("d-d to he3", temperature)
    if name not in _REACTIONS:
        raise ValueError(f'{reaction!r} isn\'t known. There are "D-T", "D-He3", "D-D", "D-D to T" and "D-D to He3"')
    low, high, gamow, mass, *c = (Num(x) for x in _REACTIONS[name])
    T = _temperature(temperature)*boltzmann_constant.value/(1000*elementary_charge.value)
    if not low*(1 - Num("1e-9")) <= T <= high*(1 + Num("1e-9")):
        raise ValueError(f"for this reaction, the temperature must be from {low} to {high} keV")
    theta = T/(1 - T*(c[1] + T*(c[3] + T*c[5]))/(1 + T*(c[2] + T*(c[4] + T*c[6]))))
    xi = (gamow**2/(4*theta))**(Num(1)/3)
    return Quantity(c[0]*theta*sqrt(xi/(mass*T**3))*exp(-3*xi)/10**6, "m^3/s")
