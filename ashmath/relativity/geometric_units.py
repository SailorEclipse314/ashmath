"""Units where c and G are 1, so that masses and times are lengths too."""

from ..constants.physical import (
    boltzmann_constant, gravitational_constant, PhysicalConstant, speed_of_light, vacuum_permittivity)
from ..core.functions import pi, sqrt
from ..core.num import Num
from ..core.vector import Vector
from ..physics.given_exactly import exact, in_unit
from ..physics.quantities import Quantity
from ..physics.unit_table import dimension, power_of, read

__all__ = ["to_geometric", "from_geometric"]


def _factor(units):
    """(what to multiply a value in SI units by to get meters to a power, that power)."""
    kg, m, s, A, K, *others = dimension(units)
    if any(others):
        raise ValueError("this can't be given in geometric units, because of its mol or cd")
    c, G = speed_of_light.value, gravitational_constant.value
    ampere = sqrt(G / (4 * pi() * vacuum_permittivity.value)) / c**3
    kelvin = boltzmann_constant.value * G / c**4
    factor = power_of(G / c**2, kg) * power_of(c, s) * power_of(ampere, A) * power_of(kelvin, K)
    return factor, kg + m + s + K


def _read(given):
    if isinstance(given, (str, PhysicalConstant)):
        given = Quantity(given)
    if not isinstance(given, Quantity):
        raise TypeError('give something with a unit, like "10 Msun"')
    return given


@exact
def to_geometric(given):
    """Turn something with a unit into geometric units, where c = G = 1 and everything is in meters.

    Parameters
    ----------
    given : str, Quantity or PhysicalConstant
        A mass, time, length, energy, charge, density and so on.

    Returns
    -------
    Num
        Its size in meters. Densities and pressures come out in 1/m^2, angular momenta in m^2,
        and speeds as parts of c.

    Raises
    ------
    ValueError
        If it has a unit that can't be turned into meters, like mol.
    TypeError
        If it has no unit.

    See Also
    --------
    from_geometric : The other way.
    schwarzschild_spacetime : Spacetimes use these units.

    Notes
    -----
    A mass M becomes G*M/c**2, a time c*t, an energy G*E/c**4, and a charge Q becomes
    Q*sqrt(G/(4*pi*epsilon_0))/c**2, as in the Reissner-Nordstrom metric. A temperature T becomes the
    energy k_B*T.

    Examples
    --------
    Half of the size of a black hole as heavy as the sun, and of one as heavy as the earth:

    >>> f"{to_geometric('1 Msun'):.5}, {to_geometric(earth_mass):.4}"
    '1476.6, 0.004435'
    >>> to_geometric("1 s")
    Num('299792458')
    """
    given = _read(given)
    return given._in_si() * _factor(given._units)[0]


@exact
def from_geometric(value, unit):
    """Turn a number in geometric units, so in meters, into an ordinary unit.

    Parameters
    ----------
    value : number
        The number in geometric units.
    unit : str
        The unit to have it in, like "Msun" or "ms".

    Returns
    -------
    Quantity
        The same with this unit.

    Raises
    ------
    ValueError
        If the unit can't be turned into meters.

    See Also
    --------
    to_geometric : The other way.

    Examples
    --------
    >>> from_geometric(299792458, "s")
    Quantity('1 s')
    >>> f"{from_geometric(1, 'kg'):.4}"
    '1.347e+27 kg'
    """
    one = Quantity(1, unit)
    return Quantity(Num(value) / (one._in_si() * _factor(read(unit))[0]), unit)


def _has_unit(given):
    """Is this text or a number with a unit, and not a plain number?"""
    if isinstance(given, (Quantity, PhysicalConstant)):
        return True
    if isinstance(given, str):
        try:
            Num(given)
        except ValueError:
            return True
    return False


def _speed(given, what="the velocity"):
    """A velocity along one direction, as a part of c. A plain number is that already."""
    return in_unit(given, "c", what) if _has_unit(given) else in_unit(given, "", what)


def _velocity(given, what="the velocity", light=False):
    """A velocity as a list of 3 parts of c. One number is along x."""
    if isinstance(given, Quantity) and isinstance(given.value, Vector):
        given = [given[k] for k in range(len(given))]
    parts = list(given) if isinstance(given, (list, tuple, Vector)) else [given]
    if len(parts) not in (1, 2, 3):
        raise ValueError(f"{what} needs 1, 2 or 3 parts")
    v = [_speed(part, what) for part in parts] + [Num(0)] * (3 - len(parts))
    size = sum(part**2 for part in v)
    if size > 1 or size == 1 and not light:
        raise ValueError(f"{what} must be below the speed of light. Plain numbers are parts of c")
    return v


def _shorter(x, digits):
    """x with this many digits."""
    old, Num.precision = Num.precision, digits
    try:
        return x + 0
    finally:
        Num.precision = old
