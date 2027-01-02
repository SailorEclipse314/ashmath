"""Crystals with a small gap: how many electrons and holes they have, what doping does, and the junction between two sides."""

from ..constants import bohr_radius, boltzmann_constant, electron_mass, elementary_charge, hartree_energy, planck_constant, vacuum_permittivity
from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..solid_state_physics.electrons import _in

__all__ = ["Semiconductor", "PNJunction"]

Q, KB = float(elementary_charge.value), float(boltzmann_constant.value)
KEV = KB / Q                                                                  # k_B in eV/K
STATES = 2 * (2 * floats.pi * float(electron_mass.value) * KB / float(planck_constant.value) ** 2) ** 1.5 * 1e-6     # for mass 1 and 1 K, in 1/cm^3
RYDBERG, BOHR, EPSILON = float(hartree_energy.to("eV").value) / 2, float(bohr_radius.to("nm").value), float(vacuum_permittivity.value)

# The gap at 0 K in eV, Varshni's alpha in eV/K and beta in K; the masses for the density of states of electrons and holes, and those for currents; the permittivity; the mobilities at 300 K in
# cm^2/(V s). Gaps of III-V crystals from Vurgaftman, Meyer and Ram-Mohan (2001), the rest from Varshni (1967), Green (1990) and the tables of the Ioffe Institute.
_KNOWN = {"Si": (1.17, 4.73e-4, 636, 1.09, 1.15, 0.26, 0.37, 11.7, 1400, 450), "Ge": (0.7437, 4.774e-4, 235, 0.55, 0.34, 0.12, 0.25, 16.2, 3900, 1900),
          "GaAs": (1.519, 5.405e-4, 204, 0.063, 0.52, 0.063, 0.38, 12.9, 8500, 400), "InP": (1.4236, 3.63e-4, 162, 0.08, 0.62, 0.08, 0.46, 12.5, 5400, 200),
          "InAs": (0.417, 2.76e-4, 93, 0.023, 0.41, 0.023, 0.33, 15.15, 40000, 500), "InSb": (0.235, 3.2e-4, 170, 0.014, 0.43, 0.014, 0.36, 16.8, 77000, 850),
          "GaSb": (0.812, 4.17e-4, 140, 0.041, 0.41, 0.041, 0.31, 15.7, 3000, 1000), "GaP": (2.35, 5.771e-4, 372, 0.79, 0.83, 0.35, 0.6, 11.1, 250, 150)}
_NAMES = {"silicon": "Si", "germanium": "Ge", "gallium arsenide": "GaAs"}


def _density(x, what):
    """A density in 1/cm^3. Plain numbers are in that already."""
    if isinstance(x, str):
        try:
            x = Num(x)
        except ValueError:
            x = Quantity(x)
    return float(_in(x, "1/cm^3", what, True))


def _kelvin(T):
    return float(_in(T, "K", "the temperature"))


def half_integral(x):
    """The Fermi-Dirac integral of order 1/2, as a float. With t = u^2 the points of a plain sum are enough for all digits."""
    if x < -36:
        return floats.exp(x)
    h, total, n = 0.05, 0.0, 1
    while True:
        u2 = (n * h) ** 2
        part = u2 / (1 + floats.exp(min(u2 - x, 700.0)))
        total += part
        if u2 > x + 2 and part < 1e-17 * total:
            return total * 4 * h / floats.sqrt(floats.pi)
        n += 1


class Semiconductor:
    """A crystal with a gap between full and empty bands, with or without foreign atoms in it.

    Parameters
    ----------
    name : str, optional
        "Si", "Ge", "GaAs", "InP", "InAs", "InSb", "GaSb" or "GaP". What you give besides replaces the numbers of the table, and without a name you must give the gap and the first two masses.
    donors, acceptors : number, str or Quantity, optional
        How many atoms there are with one electron too many, such as phosphorus in silicon, and with one too few, such as boron. Plain numbers are for each cm^3.
    donor_energy, acceptor_energy : number, optional
        How tightly each holds its electron or hole, in eV. By default as in a hydrogen atom within the crystal.
    gap : number, optional
        The gap in eV at all temperatures.
    electron_mass, hole_mass : number, optional
        The masses for the density of states, with all valleys, in masses of a free electron.
    electron_mobility, hole_mobility : number, optional
        How fast they drift at 300 K, in cm^2/(V s).
    permittivity : number, optional
        The relative permittivity.

    Raises
    ------
    ValueError
        If the name isn't known, or a number is missing.

    See Also
    --------
    PNJunction : Two sides with different doping.
    BandStructure.gap : Gaps from bands.
    BoltzmannTransport : Currents in any bands.

    Notes
    -----
    Bands are parabolas, and Fermi's statistics is exact, also for strong doping. The gap shrinks with heat as Varshni measured, and the mobility falls as T^(-3/2), which is right for pure crystals that
    aren't very cold.

    Examples
    --------
    >>> silicon = Semiconductor("Si")
    >>> f"{silicon.gap(300):.4}", f"{silicon.intrinsic_density(300):.2}"
    ('1.125 eV', '11000000000 1/cm^3')
    >>> doped = Semiconductor("Si", donors="1e16", donor_energy="0.045")
    >>> n, p = doped.carriers(300)
    >>> f"{n:.3}", f"{p:.2}", f"{doped.resistivity(300).to('ohm cm'):.2}"
    ('9960000000000000 1/cm^3', '11000 1/cm^3', '0.45 ohm cm')
    """

    def __init__(self, name=None, donors=0, acceptors=0, donor_energy=None, acceptor_energy=None, gap=None, electron_mass=None, hole_mass=None, electron_mobility=None, hole_mobility=None,
                 permittivity=None):
        name = _NAMES.get(name.lower(), name) if isinstance(name, str) else name
        if name is not None and name not in _KNOWN:
            raise ValueError(f"{name!r} isn't one of {', '.join(_KNOWN)}. For others give the gap and the masses")
        known = list(_KNOWN[name]) if name else [None] * 10
        for places, x, what in (((0,), gap, "the gap"), ((3, 5), electron_mass, "the mass of electrons"), ((4, 6), hole_mass, "the mass of holes"), ((7,), permittivity, "the permittivity"),
                                ((8,), electron_mobility, "the mobility of electrons"), ((9,), hole_mobility, "the mobility of holes")):
            if x is not None:
                x = float(_real(x, what))
                if x <= 0:
                    raise ValueError(f"{what} must be above 0")
                for k in places:
                    known[k] = x
        if gap is not None:
            known[1:3] = [0.0, 1.0]
        if None in (known[0], known[3], known[4]):
            raise ValueError("without a name this needs the gap and the masses of electrons and holes")
        self.name, self._data = name, known
        self._donors, self._acceptors = _density(donors, "the donors"), _density(acceptors, "the acceptors")
        self._bound = [None, None]
        for k, (x, count) in enumerate(((donor_energy, self._donors), (acceptor_energy, self._acceptors))):
            if x is not None:
                self._bound[k] = float(_real(x, "the energy"))
            elif count:
                self._bound[k] = self._hydrogen(known[5 + k])[0]

    def __repr__(self):
        doping = "".join(f", {n:.3g} {what}/cm^3" for n, what in ((self._donors, "donors"), (self._acceptors, "acceptors")) if n)
        return f"<Semiconductor: {self.name or 'your own'}{doping}>"

    def _need(self, place, what):
        if self._data[place] is None:
            raise ValueError(f"this needs {what}")
        return self._data[place]

    def _hydrogen(self, mass):
        """(energy in eV, radius in nm) of a charge that goes around another one inside of the crystal."""
        e = self._need(7, "the permittivity")
        return RYDBERG * mass / e ** 2, BOHR * e / mass

    def _gap(self, T):
        E, a, b = self._data[:3]
        return E - a * T * T / (T + b)

    def gap(self, temperature=300):
        """The gap at a temperature in K.

        >>> [f"{Semiconductor('GaAs').gap(T):.4}" for T in (1, 300)]
        ['1.519 eV', '1.422 eV']
        """
        return Quantity(_rounded(Num(self._gap(_kelvin(temperature))), 8), "eV")

    def _states(self, T):
        return [STATES * (self._data[k] * T) ** 1.5 for k in (3, 4)]

    def effective_densities(self, temperature=300):
        """(N_c, N_v): how many states count at the edges of the empty and the full band.

        >>> [f"{N.to('1/nm^3'):.3}" for N in Semiconductor("Si").effective_densities()]
        ['0.0286 1/nm^3', '0.0309 1/nm^3']
        """
        return tuple(Quantity(_rounded(Num(N), 8), "1/cm^3") for N in self._states(_kelvin(temperature)))

    def intrinsic_density(self, temperature=300):
        """How many electrons, and as many holes, the pure crystal has: sqrt(N_c*N_v)*exp(-gap/(2*k*T)) if they are few."""
        return Quantity(_rounded(Num(self._solved(_kelvin(temperature), 0.0, 0.0)[1]), 7), "1/cm^3")

    def _solved(self, T, donors=None, acceptors=None):
        """(chemical potential above the full band in eV, electrons, holes)."""
        donors, acceptors = self._donors if donors is None else donors, self._acceptors if acceptors is None else acceptors
        kT, gap, (Nc, Nv) = KEV * T, self._gap(T), self._states(T)

        def parts(mu):
            n, p = Nc * half_integral((mu - gap) / kT), Nv * half_integral(-mu / kT)
            up = donors / (1 + 2 * floats.exp(min(700.0, (mu - gap + self._bound[0]) / kT))) if donors else 0.0
            down = acceptors / (1 + 4 * floats.exp(min(700.0, (self._bound[1] - mu) / kT))) if acceptors else 0.0
            return n, p, n + down - p - up
        low, high = -1.0 - 40 * kT, gap + 1.0 + 40 * kT
        for _ in range(70):
            mu = (low + high) / 2
            if parts(mu)[2] > 0:
                high = mu
            else:
                low = mu
        n, p, _ = parts(mu)
        return mu, n, p

    def chemical_potential(self, temperature=300):
        """The energy where a state would be half full, above the top of the full band.

        >>> [f"{Semiconductor('Si', donors=N).chemical_potential():.3}" for N in (0, 1e14, 1e18)]
        ['0.563 eV', '0.8 eV', '1.03 eV']
        """
        return Quantity(_rounded(Num(self._solved(_kelvin(temperature))[0]), 8, 1), "eV")

    def carriers(self, temperature=300):
        """(electrons, holes) that can move, for each cm^3.

        When it's cold the electrons stay at their donors. When it's hot, more come from the full band:

        >>> doped = Semiconductor("Si", donors=1e15, donor_energy="0.045")
        >>> [round(doped.carriers(T)[0].value / 10**15, 2) for T in (50, 100, 300, 700)]
        [0.15, 0.94, 1, 27.91]
        """
        return tuple(Quantity(_rounded(Num(x), 7), "1/cm^3") for x in self._solved(_kelvin(temperature))[1:])

    def _moves(self, T):
        return [self._need(k, "the mobilities") * (300 / T) ** 1.5 for k in (8, 9)]

    def conductivity(self, temperature=300):
        """The conductivity by electrons and holes together.

        >>> f"{Semiconductor('Ge').conductivity():.2}"                              # measured: about 2.1
        '1.8 S/m'
        """
        T = _kelvin(temperature)
        (_, n, p), (a, b) = self._solved(T), self._moves(T)
        return Quantity(_rounded(Num(Q * (n * a + p * b) * 100), 7), "S/m")

    def resistivity(self, temperature=300):
        """One over the conductivity."""
        return Quantity(_rounded(1 / self.conductivity(temperature).value, 7), "ohm m")

    def hall_coefficient(self, temperature=300):
        """Hall's coefficient in a weak magnetic field. It's above 0 if holes do most of the work.

        >>> Semiconductor("Si", acceptors=1e16).hall_coefficient() > 0 * Quantity("1 m^3/C") > Semiconductor("Si", donors=1e16).hall_coefficient()
        True
        """
        T = _kelvin(temperature)
        (_, n, p), (a, b) = self._solved(T), self._moves(T)
        return Quantity(_rounded(Num((p * b * b - n * a * a) / (Q * (p * b + n * a) ** 2) * 1e-6), 7), "m^3/C")

    def donor(self):
        """(energy, radius) of an electron at a donor, as in a hydrogen atom inside of the crystal. It goes around thousands of other atoms.

        >>> [f"{x:.2}" for x in Semiconductor("GaAs").donor()]                       # measured: 5.8 meV
        ['5.2 meV', '11 nm']
        """
        E, r = self._hydrogen(self._data[5])
        return Quantity(_rounded(Num(E * 1000), 7), "meV"), Quantity(_rounded(Num(r), 7), "nm")

    def exciton(self):
        """(binding energy, radius) of an electron and a hole that go around each other.

        >>> [f"{x:.2}" for x in Semiconductor("GaAs").exciton()]                     # measured: 4.2 meV
        ['4.4 meV', '13 nm']
        """
        a, b = self._data[5:7]
        E, r = self._hydrogen(a * b / (a + b))
        return Quantity(_rounded(Num(E * 1000), 7), "meV"), Quantity(_rounded(Num(r), 7), "nm")


class PNJunction:
    """The border between a side with acceptors and a side with donors: a diode.

    Parameters
    ----------
    material : str or Semiconductor
        The crystal. Its own doping doesn't count.
    acceptors, donors : number, str or Quantity
        The doping of the p side and the n side. Plain numbers are for each cm^3.
    temperature : number, str or Quantity, optional
        In K.
    lifetime : number, str or Quantity, optional
        How long an electron among holes lives, or a hole among electrons, in seconds. Only the current needs it.

    Raises
    ------
    ValueError
        If a side has no doping.

    See Also
    --------
    Semiconductor : One side alone.
    CircuitSimulation : Diodes in circuits.

    Notes
    -----
    Near the border all electrons and holes are gone, and the charges of the foreign atoms stay, all of them (the depletion approximation). Voltages are above 0 if the p side has the plus. The current is
    the one of an ideal diode with thick sides (Shockley, 1949).

    Examples
    --------
    >>> diode = PNJunction("Si", "1e17", "1e16")
    >>> f"{diode.built_in_voltage:.3}", f"{diode.width():.3}", f"{diode.width(-10):.3}"
    ('0.771 V', '0.331 um', '1.24 um')
    >>> [f"{diode.current_density(V).to('A/cm^2'):.2}" for V in ("-1", "0.6")]
    ['-7.3e-12 A/cm^2', '0.088 A/cm^2']
    """

    def __init__(self, material, acceptors, donors, temperature=300, lifetime=1e-6):
        self.material = material if isinstance(material, Semiconductor) else Semiconductor(material)
        self._a, self._d = _density(acceptors, "the acceptors"), _density(donors, "the donors")
        if not (self._a and self._d):
            raise ValueError("both sides need doping")
        self._T, self._life = _kelvin(temperature), float(_in(lifetime, "s", "the lifetime"))
        m = self.material
        bound = m._bound
        try:
            # every foreign atom has given its charge away, as everywhere else in this model
            m._bound = [-1e3, -1e3]
            self._volt = m._solved(self._T, self._d, 0.0)[0] - m._solved(self._T, 0.0, self._a)[0]
        finally:
            m._bound = bound
        self._e = m._need(7, "the permittivity") * EPSILON

    def __repr__(self):
        return f"<PNJunction: {self.material.name or 'your own'}, {self._a:.3g} acceptors and {self._d:.3g} donors/cm^3>"

    @property
    def built_in_voltage(self):
        """The step between the two sides when no current flows."""
        return Quantity(_rounded(Num(self._volt), 8), "V")

    def _step(self, voltage):
        V = float(_volts(voltage))
        if V >= self._volt:
            raise ValueError("with so much voltage there is no empty zone any more")
        return self._volt - V

    def _wide(self, voltage):
        return floats.sqrt(2 * self._e * self._step(voltage) / Q * (1 / self._a + 1 / self._d) * 1e-6)

    def width(self, voltage=0):
        """How thick the zone without electrons and holes is, with a voltage from outside."""
        return Quantity(_rounded(Num(self._wide(voltage) * 1e6), 8), "um")

    def sides(self, voltage=0):
        """(how far it goes into the p side, how far into the n side). It's wider where there is less doping."""
        w = self._wide(voltage) * 1e6
        return tuple(Quantity(_rounded(Num(w * x / (self._a + self._d)), 8), "um") for x in (self._d, self._a))

    def field(self, voltage=0):
        """The strongest electric field, right at the border. Silicon breaks down at about 30 V/um.

        >>> f"{PNJunction('Si', 1e17, 1e16).field(-10).to('V/um'):.3}"
        '17.4 V/um'
        """
        return Quantity(_rounded(Num(2 * self._step(voltage) / self._wide(voltage)), 8), "V/m")

    def capacitance(self, voltage=0):
        """The capacitance for each area. It falls when the zone gets wider, which tunes radios."""
        return Quantity(_rounded(Num(self._e / self._wide(voltage)), 8), "F/m^2")

    def _leak(self):
        (a, b), kT = self.material._moves(self._T), KEV * self._T
        n2 = self.material._solved(self._T, 0.0, 0.0)[1] ** 2
        return Q * n2 * (floats.sqrt(a * kT / self._life) / self._a + floats.sqrt(b * kT / self._life) / self._d) * 1e4

    def current_density(self, voltage):
        """The current for each area at a voltage. Forward it grows by 10 times for each 60 mV."""
        V = float(_volts(voltage))
        if V / (KEV * self._T) > 700:
            raise ValueError("this voltage is far too high for a diode")
        return Quantity(_rounded(Num(self._leak() * floats.expm1(V / (KEV * self._T))), 7), "A/m^2")

    def profile(self, voltage=0, points=200):
        """The edges of the bands across the border, for a plot.

        Returns
        -------
        list of (Num, Num, Num)
            (place in um, top of the full band, bottom of the empty one). Energies are in eV, and 0 is the full band far in the p side.

        Examples
        --------
        >>> rows = PNJunction("Si", 1e17, 1e16).profile()
        >>> [round(x, 2) for x in rows[0]], [round(x, 2) for x in rows[-1]]
        ([-0.36, 0, 1.12], [0.63, -0.77, 0.35])
        """
        w, step, gap = self._wide(voltage) * 1e6, self._step(voltage), self.material._gap(self._T)
        left, right = w * self._d / (self._a + self._d), w * self._a / (self._a + self._d)
        out, start, end = [], -left - w, right + w
        for k in range(points):
            x = start + (end - start) * k / (points - 1)
            if x < 0:
                up = step * left / w * max(0.0, 1 + x / left) ** 2
            else:
                up = step * (1 - right / w * max(0.0, 1 - x / right) ** 2)
            out.append((_rounded(Num(x), 8, 1), _rounded(Num(-up), 8, 1), _rounded(Num(gap - up), 8, 1)))
        return out


def _volts(V):
    if isinstance(V, str):
        try:
            return Num(V)
        except ValueError:
            V = Quantity(V)
    return Num(V.to("V").value) if isinstance(V, Quantity) else _real(V, "the voltage")
