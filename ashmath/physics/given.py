"""Reads what people give to the functions of physics: text with a unit, a Quantity or a number."""

from ..core.dual import _primal
from ..core.num import Num
from ..core.vector import Vector
from .quantities import Quantity
from .unit_table import dimension, read

__all__ = []


def to_si(value, unit, name, low=None, above=None):
    """value as a Num in this unit. A plain number is in it already. It must be at least low, or
    more than above."""
    if not isinstance(value, (Quantity, Num)):
        try:
            value = Num(value)
        except (TypeError, ValueError):
            value = Quantity(value)
    if isinstance(value, Quantity):
        if dimension(value._units) != dimension(read(unit)):
            raise ValueError(f"{name} must be in {unit or 'plain numbers'}, not "
                             f"{value.unit or 'a plain number'}")
        value = value.to(unit).value if unit else value._plain()
    if not isinstance(value, Num):
        raise TypeError(f"{name} must be one number")
    if low is not None and not (value.is_real() and value >= low):
        raise ValueError(f"{name} must be {low} or more")
    if above is not None and not (value.is_real() and value > above):
        raise ValueError(f"{name} must be more than {above}")
    return value


def to_si_vector(value, unit, name, size=3):
    """value as a Vector of Nums in this unit: a Quantity, or a list whose parts can have units."""
    if isinstance(value, Quantity):
        value = [value[k] for k in range(len(value))]
    if not isinstance(value, (list, tuple, Vector)) or len(value) != size:
        raise ValueError(f"{name} needs {size} parts, like {[0] * (size - 1) + [1]}")
    return Vector([to_si(part, unit, name) for part in value])


def read_angle(value, name="the angle"):
    """An angle in radians. A plain number is in degrees, as in physics_equation."""
    return to_si(Quantity(to_si(value, "deg", name), "deg"), "rad", name)


def degrees(radians):
    """An angle in radians as a Quantity in degrees."""
    return Quantity(radians, "rad").to("deg")


def whole(n, name, low=0):
    """n as an int that is at least low."""
    n = Num(n)
    if not n.is_integer() or n < low:
        raise ValueError(f"{name} must be a whole number, {low} or more")
    return int(n)


def settled(work_out, digits, start=8, most=400, size=0):
    """work_out(n) for growing n, until its numbers stay the same to this many digits.

    It gives a list of numbers. They can carry slopes for derivatives, so that partial() works
    with fields that are sums over many pieces. size is how large the pieces are, because where they
    cancel, the digits count from there."""
    n, before = start, None
    while n <= most:
        now = work_out(n)
        plain = [_primal(x) for x in now]
        if before is not None:
            top = max([size, *(abs(x) for x in plain)])
            if max(abs(a - b) for a, b in zip(plain, before)) <= top * Num(10) ** -digits:
                return now
        before, n = plain, n * 3 // 2
    raise ArithmeticError(f"couldn't work this out to {digits} digits. The point may be very close "
                          "to a wire, or the field may change too fast")
