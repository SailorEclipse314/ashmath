"""Names of orbits in a nucleus, such as 1f7/2, and spins as twice their value."""

import re

from ..core.num import Num

__all__ = []

LETTERS = "spdfghijklmno"
# The usual order of the orbits, with the magic numbers after them
ORDER = ("1s1/2 1p3/2 1p1/2 1d5/2 2s1/2 1d3/2 1f7/2 2p3/2 1f5/2 2p1/2 1g9/2 1g7/2 2d5/2 2d3/2 3s1/2 1h11/2 1h9/2 2f7/2 1i13/2 3p3/2 2f5/2 3p1/2 "
         "2g9/2 1i11/2 1j15/2 3d5/2 4s1/2 2g7/2 3d3/2").split()


def orbit(name):
    """(n, l, 2j) of "1f7/2", where n counts from 1 for each l."""
    found = re.fullmatch(r"\s*(\d+)([a-z])(\d+)/2\s*", str(name))
    if not found or found[2] not in LETTERS:
        raise ValueError(f"{name!r} isn't an orbit like 1f7/2")
    n, l, j = int(found[1]), LETTERS.index(found[2]), int(found[3])
    if n < 1 or abs(2 * l - j) != 1:
        raise ValueError(f"there is no orbit {name}: j is l + 1/2 or l - 1/2, and n starts at 1")
    return n, l, j


def named(n, l, j):
    return f"{n}{LETTERS[l]}{j}/2"


def half(twice):
    """Twice a spin as text."""
    return str(twice // 2) if twice % 2 == 0 else f"{twice}/2"


def spin(twice):
    return Num(twice) / 2
