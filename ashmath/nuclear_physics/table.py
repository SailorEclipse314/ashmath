"""The table of everything that was measured about nuclides, in nuclides.txt. It's read the first time that it's needed."""

import os
from functools import lru_cache

from ..constants import atomic_mass, electron_mass, helion_mass, neutron_mass
from ..core.num import Num
from .units import mass_unit

__all__ = []


class Record:
    """One line of the table. Texts become numbers only when they're asked for."""

    __slots__ = ("_mass", "_ground", "half_life", "spin", "_decays", "_abundance", "measured", "_exact")

    def __init__(self, parts, ground=None):
        mass, self.half_life, self.spin, self._decays, *more = parts
        self.measured = mass[-1] != "#" and (ground is None or ground.measured)
        self._mass, self._ground, self._abundance, self._exact = mass.rstrip("#"), ground, more[0] if more else None, None

    @property
    def excess(self):
        """The mass of the neutral atom less A mass units, in MeV."""
        if self._exact is None:
            self._exact = Num(self._mass) / 1000 + (self._ground.excess if self._ground else 0)
        return self._exact

    @property
    def abundance(self):
        return None if self._abundance is None else Num(self._abundance) / 100

    @property
    def decays(self):
        """{mode: fraction, or None if it isn't known}"""
        out = {}
        if self._decays != "-":
            for part in self._decays.split(","):
                mode, _, fraction = part.partition("=")
                out[mode] = Num(fraction) if fraction else None
        return out


@lru_cache(maxsize=None)
def records():
    """{(Z, A, level): Record}, where the level is "" or "m" or "n" for the first two isomers."""
    from ..atomic_physics.atoms import SYMBOLS
    from ..molecular_physics.molecules import MASSES
    out = {}
    with open(os.path.join(os.path.dirname(__file__), "nuclides.txt"), encoding="utf-8") as file:
        for line in file:
            if line[0] == "#":
                continue
            Z, A, *parts = line.split()
            level = A[-1] if A[-1] in "mn" else ""
            Z, A = int(Z), int(A.rstrip("mn"))
            out[Z, A, level] = Record(parts, out[Z, A, ""] if level else None)
    # a few are known better
    out[0, 1, ""]._exact = (neutron_mass.value / atomic_mass.value - 1) * mass_unit()
    out[2, 3, ""]._exact = ((helion_mass.value + 2 * electron_mass.value) / atomic_mass.value - 3) * mass_unit() - Num("79.0052e-6")
    for symbol, mass in MASSES.items():
        mass = Num(mass)
        A = round(float(mass))
        Z = 1 if symbol in "DT" else SYMBOLS.index(symbol) + 1
        exact, record = (mass - A) * mass_unit(), out[Z, A, ""]
        if abs(exact - record.excess) < Num("0.0005"):                         # the same value with more digits
            record._exact = exact
    return out
