"""Reads what someone gives for a quantity: text with a unit, a Quantity, or a plain number."""

from functools import wraps

from ..constants.physical import PhysicalConstant
from ..core.functions import pi
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from .quantities import Quantity, _more_digits, _rounded, kind_of
from .unit_table import dimension, is_offset, read

__all__ = []


def rounded(x):
    """x, or everything in it, to Num.precision digits."""
    if isinstance(x, Quantity):
        return Quantity(rounded(x.value), x.unit)
    if isinstance(x, (Num, Vector)):
        return _rounded(x)
    if isinstance(x, Matrix):
        return Matrix([[c + 0 for c in row] for row in x.entries])
    if isinstance(x, (list, tuple)):
        return type(x)(rounded(part) for part in x)
    if isinstance(x, dict):
        return {key: rounded(part) for key, part in x.items()}
    return x._rounded() if hasattr(x, "_rounded") else x


def exact(f):
    """f worked out with 10 digits more and then rounded, so that 5 doesn't come out as 4.99999."""
    @wraps(f)
    def with_more(*args, **options):
        with _more_digits():
            found = f(*args, **options)
        return rounded(found)
    return with_more


def in_unit(given, unit, what):
    """given as a real Num in this unit. A plain number is in the unit already."""
    if isinstance(given, str):
        try:
            given = Num(given)
        except ValueError:
            given = Quantity(given)
    elif isinstance(given, PhysicalConstant):
        given = Quantity(given)
    if isinstance(given, Quantity):
        units = read(unit)
        if dimension(given._units) != dimension(units):
            raise ValueError(f"{what} must be in {unit or 'plain numbers'}, not "
                             f"{given.unit or 'a plain number'}, which is for {kind_of(given._units)}")
        if is_offset(given._units):                       # 5 degC warmer is 5 K warmer
            given = Quantity(given.value, "K") if given.unit == "degC" else \
                Quantity(given.value, "degR")
        given = given.to(unit).value if unit else given._plain()
    given = Num(given)
    if not given.is_real():
        raise TypeError(f"{what} must be a real number")
    return given


def positive(given, unit, what):
    """The same for something that must be above 0."""
    given = in_unit(given, unit, what)
    if not given > 0:
        raise ValueError(f"{what} must be above 0")
    return given


@exact
def angle(given, what="the angle"):
    """An angle in radians. A plain number is in degrees."""
    return in_unit(given, "deg", what) * pi() / 180
