"""What was measured about nuclides. Without the full table these are the common isotopes that molecules are made of."""

from functools import lru_cache

from ..constants import atomic_mass, electron_mass, helion_mass, neutron_mass
from ..core.num import Num
from .units import mass_unit

__all__ = []


class Record:
    """One line of the table: the mass excess of the neutral atom in MeV, the half-life in seconds (None for a stable one), the spin with its parity, and the decays."""

    __slots__ = ("excess", "error", "half_life", "spin", "decays")

    def __init__(self, excess, error=None, half_life=None, spin=None, decays=None):
        self.excess, self.error, self.half_life, self.spin, self.decays = excess, error, half_life, spin, decays or {}


@lru_cache(maxsize=None)
def records():
    """{(Z, A, level): Record}, where the level is "" or "m" for the first isomer."""
    from ..atomic_physics.atoms import SYMBOLS
    from ..molecular_physics.molecules import MASSES
    out = {(0, 1, ""): Record((neutron_mass.value / atomic_mass.value - 1) * mass_unit())}
    out[2, 3, ""] = Record(((helion_mass.value + 2 * electron_mass.value) / atomic_mass.value - 3) * mass_unit() - Num("79.0052e-6"))
    for symbol, mass in MASSES.items():
        mass = Num(mass)
        A = round(float(mass))
        Z = 1 if symbol in "DT" else SYMBOLS.index(symbol) + 1
        out[Z, A, ""] = Record((mass - A) * mass_unit())
    return out
