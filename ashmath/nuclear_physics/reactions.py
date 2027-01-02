"""Nuclei that hit each other: energies, cross sections, and how fast stars burn."""

import re

from ..constants import atomic_mass, boltzmann_constant, electronvolt, fine_structure_constant
from ..core.functions import cos, exp, ln, pi, sin, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from .nuclides import Nuclide
from .units import coulomb, electron, hbar_c, light_speed, mass_unit, mev, positive, shown

__all__ = ["NuclearReaction", "rutherford_cross_section", "mott_cross_section", "breit_wigner_cross_section", "klein_nishina_cross_section",
           "stopping_power", "fusion_rate"]


class _Light:
    """What takes part without being a nucleus."""

    def __init__(self, name, Z, mass):
        self.name, self.Z, self.A, self._mass = name, Z, 0, mass

    def _bare(self):
        return electron() if self._mass else Num(0)

    def __repr__(self):
        return repr(self.name)


_LIGHT = {"gamma": ("gamma", 0, 0), "e-": ("e-", -1, 1), "e+": ("e+", 1, 1), "nu": ("nu", 0, 0), "antinu": ("antinu", 0, 0)}


def _side(text):
    found = []
    for word in re.split(r"\s+\+\s+", text.strip()):
        many = re.fullmatch(r"(\d+)\s+(\S.*)", word)
        count, name = (int(many[1]), many[2]) if many else (1, word)
        found += [_Light(*_LIGHT[name]) if name in _LIGHT else Nuclide(name)] * count
    return found


def _angle(x):
    """An angle as radians. Plain numbers are radians, as everywhere."""
    return Num(x.to("rad").value) if isinstance(x, Quantity) else Num(Quantity(x).to("rad").value) if isinstance(x, str) and not _plain(x) else _real(x, "the angle")


def _plain(x):
    try:
        Num(x)
        return True
    except ValueError:
        return False


class NuclearReaction:
    """What happens when two nuclei meet, or when one falls apart.

    Parameters
    ----------
    text : str
        Such as "d + t -> alpha + n" or "n + U-235 -> Ba-141 + Kr-92 + 3 n", with spaces around each +. Besides nuclides there are "gamma", "e-", "e+", "nu" and "antinu".

    Raises
    ------
    ValueError
        If it can't be read, or the charge or the number of nucleons changes.

    See Also
    --------
    Nuclide : The masses that it uses.
    fusion_rate : How fast it goes in a hot gas.
    ReactionNetwork : Many reactions at once, with their rates.

    Notes
    -----
    Everything starts with the nuclei alone, without their electrons. All motion follows relativity.

    Examples
    --------
    >>> fusion = NuclearReaction("d + t -> alpha + n")
    >>> f"{fusion.energy():.5}"
    '17.589 MeV'
    >>> f"{fusion.particle_energy('10 keV', '90 deg', 1):.4}"                     # the neutron
    '14.03 MeV'
    """

    def __init__(self, text):
        sides = re.split(r"\s*->\s*", str(text))
        if len(sides) != 2 or not all(sides):
            raise ValueError("a reaction looks like d + t -> alpha + n")
        self.before, self.after = map(_side, sides)
        for what, name in (("charge", "Z"), ("number of nucleons", "A")):
            left, right = (sum(getattr(x, name) for x in side) for side in (self.before, self.after))
            if left != right:
                raise ValueError(f"the {what} isn't the same before and after: {left} and {right}")
        self.text = " -> ".join(" + ".join(x.name if isinstance(x, _Light) else str(x) for x in side) for side in (self.before, self.after))

    def __repr__(self):
        return f"NuclearReaction({self.text!r})"

    def _released(self):
        return sum((x._bare() for x in self.before), Num(0)) - sum((x._bare() for x in self.after), Num(0))

    def energy(self):
        """The energy Q that is set free. Below 0 it has to be brought along."""
        return shown(self._released(), digits=10)

    def _pair(self):
        if len(self.before) != 2:
            raise ValueError("this needs two particles at the start")
        return self.before

    def threshold(self):
        """The least kinetic energy that the first one needs to have if the second rests. 0 if energy is set free.

        >>> f"{NuclearReaction('p + t -> n + helion').threshold():.4}"
        '1.019 MeV'
        """
        _, target = self._pair()
        Q = self._released()
        if Q >= 0:
            return shown(0)
        positive(target._bare(), "the mass of the second one")
        return shown(-Q * (sum(x._bare() for x in self.before) + sum(x._bare() for x in self.after)) / (2 * target._bare()), digits=10)

    def coulomb_barrier(self):
        """The energy of the two nuclei when they touch, with 1.2 fm times the cube root of A for each.

        >>> f"{NuclearReaction('d + t -> alpha + n').coulomb_barrier():.2}"
        '0.44 MeV'
        """
        a, b = self._pair()
        if not a.Z * b.Z:
            return shown(0)
        return shown(a.Z * b.Z * coulomb() / (Num("1.2") * (Num(max(a.A, 1)).root(3) + Num(max(b.A, 1)).root(3))))

    def _reduced(self):
        a, b = (x._bare() for x in self._pair())
        return a * b / (a + b)

    def gamow_energy(self):
        """E_G: nuclei with the energy E get through the electric wall with about the chance exp(-sqrt(E_G/E))."""
        a, b = self._pair()
        return shown(2 * self._reduced() * (pi() * fine_structure_constant.value * a.Z * b.Z) ** 2)

    def gamow_peak(self, temperature):
        """(energy, width) of the nuclei that do most of the fusing in a hot gas.

        The temperature is in kelvins, or an energy such as "10 keV".

        >>> [f"{E.to('keV'):.3}" for E in NuclearReaction("p + p -> d + e+ + nu").gamow_peak(15.7e6)]      # in the Sun
        ['6.09 keV', '6.63 keV']
        """
        kT = _thermal(temperature)
        peak = (self.gamow_energy().value * kT ** 2 / 4).root(3)
        return shown(peak), shown(4 * sqrt(peak * kT / 3))

    def particle_energy(self, energy, angle, which=0):
        """The kinetic energy of one of two products that flies away at some angle, if the second one at the start rests.

        Parameters
        ----------
        energy : number, str or Quantity
            The kinetic energy of the first one, in MeV.
        angle : number, str or Quantity
            From the direction of the first one, in radians or with a unit.
        which : int, optional
            0 for the first product, 1 for the second.

        Returns
        -------
        Quantity
            The kinetic energy. Close to the threshold two are possible, and this is the larger one. None if nothing gets there.

        Raises
        ------
        ValueError
            If there aren't two products.

        Examples
        --------
        >>> f"{NuclearReaction('n + p -> n + p').particle_energy(2, '45 deg'):.3}"        # half is left
        '0.998 MeV'
        """
        a, b = (x._bare() for x in self._pair())
        if len(self.after) != 2 or which not in (0, 1):
            raise ValueError("this needs two products, and which is 0 or 1")
        m, M = self.after[which]._bare(), self.after[1 - which]._bare()
        T, c = mev(energy), cos(_angle(angle))
        if T < 0:
            raise ValueError("the energy must be 0 or more")
        E = T + a + b
        p = sqrt(T * (T + 2 * a))
        s = (E - p) * (E + p)
        # E*W - p*c*sqrt(W^2 - m^2) = k, for the energy W of the product
        k = (s + (m - M) * (m + M)) / 2
        root = k * k - m * m * (E * E - (p * c) ** 2)
        if s < (m + M) ** 2 * (1 - Num(10) ** -30) or root < 0:
            return None
        W = (E * k + p * c * sqrt(root)) / (E * E - (p * c) ** 2)
        if c < 0 and E * W > k * (1 + Num(10) ** -30):                          # E*W - k is p*c*p', so this one flies to the other side
            return None
        return shown(max(W - m, Num(0)), digits=10)


def _thermal(temperature):
    """k_B*T in MeV, from kelvins or an energy."""
    if isinstance(temperature, str) and not _plain(temperature):
        temperature = Quantity(temperature)
    if isinstance(temperature, Quantity):
        try:
            return positive(mev(temperature), "the temperature")
        except ValueError:
            temperature = temperature.to("K").value
    return positive(Num(temperature), "the temperature") * boltzmann_constant.value / (electronvolt.value * 10 ** 6)


def _charge(x):
    return x.Z if isinstance(x, Nuclide) else _count_of(x, "a charge") if isinstance(x, int) else Nuclide(x).Z


def rutherford_cross_section(first, second, energy, angle):
    """How often charged nuclei bounce off each other into some direction, without the strong force.

    Parameters
    ----------
    first, second : Nuclide, str or int
        The two nuclei, or their numbers of protons.
    energy : number, str or Quantity
        Their kinetic energy together as seen from the center of mass, in MeV. If the second one is much heavier, that's the energy of the first one.
    angle : number, str or Quantity
        By how much they turn, in radians or with a unit, also seen from the center of mass.

    Returns
    -------
    Quantity
        In barns for each steradian.

    Raises
    ------
    ValueError
        If the energy isn't above 0, or the angle isn't above 0 and at most 180 degrees.

    See Also
    --------
    mott_cross_section : For fast electrons.
    RadialPotential.scattering : Any short force.

    Examples
    --------
    Alpha particles of 5 MeV on gold. Few come back, but more than anybody expected in 1909:

    >>> [f"{rutherford_cross_section('alpha', 'Au-197', 5, angle):.3}" for angle in ("10 deg", "90 deg", "180 deg")]
    ['22400 b', '5.18 b', '1.29 b']
    """
    E, theta = positive(mev(energy), "the energy"), _scattering_angle(angle)
    size = _charge(first) * _charge(second) * coulomb() / (4 * E * sin(theta / 2) ** 2)
    return shown(size ** 2 / 100, "b")


def _scattering_angle(angle):
    theta = _angle(angle)
    if not 0 < theta <= pi() * (1 + Num(10) ** -20):
        raise ValueError("the angle must be above 0 and at most 180 degrees")
    return theta


def mott_cross_section(nucleus, energy, angle, form_factor=1):
    """How often fast electrons are turned by a nucleus. That's how the sizes of nuclei were measured.

    Parameters
    ----------
    nucleus : Nuclide, str or int
        The nucleus, or its number of protons. It's taken to be so heavy that it stays where it is.
    energy : number, str or Quantity
        The kinetic energy of the electrons, in MeV.
    angle : number, str or Quantity
        By how much they turn, in radians or with a unit.
    form_factor : number or function, optional
        How much less comes from a nucleus that isn't a point: a number, or a function of the momentum transfer q in 1/fm.

    Returns
    -------
    Quantity
        In barns for each steradian.

    Raises
    ------
    ValueError
        If the energy isn't above 0, or the angle isn't above 0 and at most 180 degrees.

    See Also
    --------
    rutherford_cross_section : For slow particles.

    Examples
    --------
    A ball of charge as large as lead gives dark rings, like light behind a small disk:

    >>> def ball(q, R=Num("7.1")):
    ...     return 3*(sin(q*R) - q*R*cos(q*R))/(q*R)**3
    >>> [f"{mott_cross_section('Pb-208', 200, angle, ball).to('mb'):.3}" for angle in ("30 deg", "38 deg", "45 deg")]
    ['3.85 mb', '0.05 mb', '0.241 mb']
    """
    T, theta = positive(mev(energy), "the energy"), _scattering_angle(angle)
    m = electron()
    p2 = T * (T + 2 * m)
    speed2 = p2 / (T + m) ** 2
    half = sin(theta / 2) ** 2
    q = 2 * sqrt(p2 * half) / hbar_c()
    F = form_factor(q) if callable(form_factor) else _real(form_factor, "the form factor")
    size = _charge(nucleus) * coulomb() / (2 * sqrt(p2 * speed2) * half)
    return shown(size ** 2 * (1 - speed2 * half) * F ** 2 / 100, "b")


def breit_wigner_cross_section(energy, resonance, entrance, exit=None, total=None, mass=None, spin_factor=1):
    """The peak in a cross section where the two particles nearly make a level of a new nucleus.

    Parameters
    ----------
    energy : number, str or Quantity
        The kinetic energy of both seen from the center of mass, in MeV.
    resonance : number, str or Quantity
        The energy of the peak.
    entrance : number, str or Quantity
        The width for falling apart into what came in.
    exit : number, str or Quantity, optional
        The width for what is counted. By default it's `entrance`, for particles that come back out.
    total : number, str or Quantity, optional
        The width of everything together. By default the two widths are all there are.
    mass : number or Quantity, optional
        The reduced mass in atomic mass units. By default that of a neutron and something heavy.
    spin_factor : number, optional
        (2J + 1)/((2s1 + 1)(2s2 + 1)) for the spins of the level and the two particles.

    Returns
    -------
    Quantity
        In barns.

    Raises
    ------
    ValueError
        If the energy isn't above 0, or a width is below 0.

    See Also
    --------
    NuclearReaction : The energies.
    voigt_profile : If the nuclei also move because they're warm.

    Notes
    -----
    It's ``pi/k^2*spin_factor*entrance*exit/((E - E_r)^2 + total^2/4)``. The widths are taken as constant. For slow neutrons the entrance width grows like
    sqrt(E), so give it at that energy.

    Examples
    --------
    Xenon-135 swallows slow neutrons like nothing else, because of a level at 0.084 eV. That stops reactors after they are turned off:

    >>> peak = breit_wigner_cross_section("0.084 eV", "0.084 eV", "0.0241 eV", "0.0937 eV", spin_factor=0.625)
    >>> f"{peak:.2}"
    '3200000 b'
    """
    E, top = positive(mev(energy), "the energy"), mev(resonance)
    into = mev(entrance, "a width")
    out = into if exit is None else mev(exit, "a width")
    whole = (into if exit is None else into + out) if total is None else mev(total, "a width")
    if min(into, out) < 0 or whole <= 0:
        raise ValueError("the widths must be above 0")
    if mass is None:
        m = Nuclide("n")._bare()
    else:
        m = positive(Num(mass.to("u").value) if isinstance(mass, Quantity) else _real(mass, "the mass"), "the mass") * mass_unit()
    k2 = 2 * m * E / hbar_c() ** 2
    return shown(pi() / k2 * _positive_number(spin_factor, "the spin factor") * into * out / ((E - top) ** 2 + whole ** 2 / 4) / 100, "b")


def klein_nishina_cross_section(energy, angle=None):
    """How often light of high energy is turned by a free electron (Klein and Nishina, 1929).

    Parameters
    ----------
    energy : number, str or Quantity
        Of one photon, in MeV.
    angle : number, str or Quantity, optional
        By how much it turns. Without it you get all directions together.

    Returns
    -------
    Quantity
        In barns for each electron, or in barns for each steradian if there is an angle.

    Raises
    ------
    ValueError
        If the energy isn't above 0.

    See Also
    --------
    physics_equation : "compton scattering" is how much longer the wave gets.

    Examples
    --------
    >>> f"{klein_nishina_cross_section('1 eV'):.4}", f"{klein_nishina_cross_section(0.6617):.4}"
    ('0.6652 b', '0.2562 b')
    """
    x = positive(mev(energy), "the energy") / electron()
    r2 = (coulomb() / electron()) ** 2 / 100
    if angle is not None:
        c = cos(_angle(angle))
        ratio = 1 / (1 + x * (1 - c))
        return shown(r2 / 2 * ratio ** 2 * (ratio + 1 / ratio - 1 + c * c), "b")
    old, Num.precision = Num.precision, Num.precision + 30                      # the parts nearly cancel for small x
    try:
        big = 1 + 2 * x
        whole = 2 * pi() * r2 * ((1 + x) / x ** 2 * (2 * (1 + x) / big - ln(big) / x) + ln(big) / (2 * x) - (1 + 3 * x) / big ** 2)
    finally:
        Num.precision = old
    return shown(whole, "b")


def stopping_power(particle, energy, charge, mass_number, density=1, excitation=None):
    """How much energy a fast charged particle loses on its way through something (Bethe, 1932).

    Parameters
    ----------
    particle : Nuclide or str
        What flies, such as "p" or "alpha". Not an electron.
    energy : number, str or Quantity
        Its kinetic energy, in MeV.
    charge, mass_number : number
        Z and A of what it flies through. For water take the averages 10 and 18.015.
    density : number or Quantity, optional
        In g/cm^3.
    excitation : number, str or Quantity, optional
        The mean energy I that its electrons take up. By default about 16 eV times Z^0.9. For water it's 75 eV.

    Returns
    -------
    Quantity
        In MeV/cm.

    Raises
    ------
    ValueError
        If the particle is slower than the electrons, where this formula doesn't hold.

    See Also
    --------
    NuclearReaction : Where fast particles come from.

    Examples
    --------
    Protons in water, as for treating tumors. They lose the most just before they stop:

    >>> [f"{stopping_power('p', E, 10, 18.015, excitation='75 eV'):.3}" for E in (200, 50, 5)]
    ['4.49 MeV/cm', '12.5 MeV/cm', '80.1 MeV/cm']
    """
    particle, T = Nuclide(particle), positive(mev(energy), "the energy")
    Z, A = _positive_number(charge, "the charge"), _positive_number(mass_number, "the mass number")
    rho = positive(Num(density.to("g/cm^3").value) if isinstance(density, Quantity) else _real(density, "the density"), "the density")
    mean = Num(16) * Z ** Num("0.9") / 10 ** 6 if excitation is None else positive(mev(excitation), "the excitation energy")
    M, m = particle._bare(), electron()
    g = T / M + 1
    bg2 = g * g - 1
    b2 = bg2 / g ** 2
    most = 2 * m * bg2 / (1 + 2 * g * m / M + (m / M) ** 2)
    inside = ln(2 * m * bg2 * most / mean ** 2) / 2 - b2
    if inside <= 0 or 2 * m * bg2 < mean:
        raise ValueError("the particle is too slow for this formula")
    factor = 4 * pi() * coulomb() ** 2 / m / 10 ** 26 / (atomic_mass.value * 1000)     # MeV cm^2/g: fm^2 are 1e-26 cm^2
    return shown(factor * rho * particle.Z ** 2 * Z / A / b2 * inside, "MeV/cm")


def fusion_rate(reaction, temperature, s_factor):
    """How often two kinds of nuclei fuse in a hot gas: the average of the cross section times the speed.

    Parameters
    ----------
    reaction : NuclearReaction or str
        The reaction.
    temperature : number, str or Quantity
        In kelvins, or an energy such as "1.5 keV".
    s_factor : number, str, Quantity or function
        The astrophysical S-factor in MeV barn, which is what is left of the cross section without 1/E and the electric wall. Or a function of the energy in MeV.

    Returns
    -------
    Quantity
        In cm^3/s. Times both densities it's the number of reactions in each cm^3 and second. If the two nuclei are the same, divide that by 2.

    Raises
    ------
    ValueError
        If one of the nuclei has no charge.

    See Also
    --------
    fusion_reactivity : Measured values for the reactions in reactors, where resonances matter.
    NuclearReaction.gamow_peak : Which nuclei do it.

    Examples
    --------
    Two protons in the middle of the Sun. Each one waits for billions of years, so the Sun lasts long:

    >>> rate = fusion_rate("p + p -> d + e+ + nu", 15.7e6, 4.01e-25)
    >>> protons = Quantity("3.1e25 1/cm^3")
    >>> f"{(1 / (rate * protons)).to('Gyr'):.2}"
    '6.9 Gyr'
    """
    reaction = reaction if isinstance(reaction, NuclearReaction) else NuclearReaction(reaction)
    kT = _thermal(temperature)
    EG, m = reaction.gamow_energy().value, reaction._reduced()
    if not EG:
        raise ValueError("both nuclei need a charge")
    if isinstance(s_factor, str) and not _plain(s_factor):
        s_factor = Quantity(s_factor)
    if isinstance(s_factor, Quantity):
        s_factor = Num(s_factor.to("MeV b").value)
    S = s_factor if callable(s_factor) else (lambda E, c=_real(s_factor, "the S-factor"): c)
    from ..calculus import gauss_rule
    old, Num.precision = Num.precision, 20
    try:
        peak = (EG * kT ** 2 / 4).root(3)
        middle, wide = sqrt(peak), sqrt(peak * kT).sqrt()
        # over v = sqrt(E), where the peak is nearly a bell curve
        low, high = max(middle - 9 * wide, middle / 1000), middle + 9 * wide
        total = Num(0)
        for x, w in zip(*gauss_rule("legendre", 80)):
            v = (low + high) / 2 + (high - low) / 2 * x
            E = v * v
            total += w * (high - low) / 2 * 2 * v * _real(S(E), "the S-factor") * exp(-E / kT - sqrt(EG) / v)
        average = sqrt(8 / (pi() * m)) * kT ** (-Num(3) / 2) * total               # in units of c*barn
    finally:
        Num.precision = old
    return shown(average * light_speed() * Num("1e-13") * Num("1e-24"), "cm^3/s", 9)
