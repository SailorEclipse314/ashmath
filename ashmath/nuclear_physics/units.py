"""Nuclear units: energies in MeV, lengths in fm, and what turns plain numbers and quantities into them."""

from ..constants import atomic_mass, electron_mass, elementary_charge, fine_structure_constant, reduced_planck_constant, speed_of_light
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity

__all__ = []


def hbar_c():
    """In MeV*fm: 197.327."""
    return reduced_planck_constant.value * speed_of_light.value / elementary_charge.value * 10 ** 9


def coulomb():
    """e^2/(4*pi*epsilon_0) in MeV*fm: 1.43996."""
    return fine_structure_constant.value * hbar_c()


def mass_unit():
    """One atomic mass unit in MeV: 931.494."""
    return atomic_mass.value * speed_of_light.value ** 2 / (elementary_charge.value * 10 ** 6)


def electron():
    """The mass of the electron in MeV: 0.510999."""
    return electron_mass.value * speed_of_light.value ** 2 / (elementary_charge.value * 10 ** 6)


def light_speed():
    """In fm/s."""
    return speed_of_light.value * 10 ** 15


def mev(x, what="the energy"):
    """An energy as a number of MeV. Plain numbers are in MeV already."""
    if isinstance(x, str):
        try:
            return Num(x)
        except ValueError:
            x = Quantity(x)
    return Num(x.to("MeV").value) if isinstance(x, Quantity) else _real(x, what)


def positive(x, what):
    if not x > 0:
        raise ValueError(f"{what} must be above 0")
    return x


def shown(x, unit="MeV", digits=12):
    return Quantity(_rounded(Num(x), digits), unit)


def seconds(x, what="the time"):
    """A time as a number of seconds."""
    if isinstance(x, str):
        try:
            return Num(x)
        except ValueError:
            x = Quantity(x)
    return Num(x.to("s").value) if isinstance(x, Quantity) else _real(x, what)
