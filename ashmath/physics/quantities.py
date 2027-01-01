"""Numbers with units, which convert, multiply, and refuse to add meters to seconds."""

import re
from contextlib import contextmanager

from ..calculus.to_infinity import _as_infinity
from ..constants.physical import PhysicalConstant
from ..core import state
from ..core.dual import _Dual
from ..core.expressions import Expr
from ..core.fraction import Fraction
from ..core.interval import Interval
from ..core.num import Num
from ..core.vector import Vector
from .unit_table import (
    BASE, KINDS, NOTHING, UNITS, dimension, factor, find, is_offset, power_of, read, si_units,
    write)

__all__ = ["Quantity", "units"]

_NUMBER = re.compile(r"\s*(?:([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)"
                     r"(?:\s*[x×*]\s*10\s*(?:\^|\*\*)\s*([+-]?\d+))?|\(([^()]*)\))(.*)", re.S)


@contextmanager
def _more_digits():
    """10 digits more, so that converting there and back gives the same number."""
    old, tracing = Num.precision, state._tracing[0]
    Num.precision, state._tracing[0] = old + 10, 0
    try:
        yield
    finally:
        Num.precision, state._tracing[0] = old, tracing


def _rounded(value):
    """value to Num.precision digits."""
    if isinstance(value, Vector):
        return Vector([_rounded(part) for part in value])
    return value if isinstance(value, Expr) else value + 0


def _is_number(value):
    """Is this a number that a Quantity can hold, or one of the stand-ins that derivative and
    integral give to a function?"""
    return isinstance(value, (Num, Vector, Interval, _Dual)) or (
        isinstance(value, Expr) and state._units[0] > 0)


def _read_text(text):
    """'5 m/s' as (Num, units)."""
    match = _NUMBER.fullmatch(text)
    if not match:
        raise ValueError(f"not a number with a unit: {text!r}")
    number, ten, in_brackets, unit = match.groups()
    value = Num(number or in_brackets)
    if ten:
        value *= Num(10) ** int(ten)
    return value, read(unit)


class Quantity(state._WithUnits):
    """A number with a unit, such as 5 m/s.

    Parameters
    ----------
    value : str, number, Vector, list, Interval, PhysicalConstant or Quantity
        Text with both, like ``"5 m/s"``, or only the number, which can be inf. A list becomes a
        Vector. Its parts can have units.
    unit : str, optional
        The unit, like ``"m/s"``. For something that has a unit already, this converts it.

    Raises
    ------
    ValueError
        If the text or the unit can't be read, or if units don't fit together.

    See Also
    --------
    units : The units you can use.
    physics_equation : Equations that take and give numbers with units.
    physical_constants : Constants of nature, for example Quantity(electron_mass).

    Notes
    -----
    ``+ - * / **``, abs, comparing, and f-strings work. Adding or comparing things that don't fit,
    such as meters and seconds, raises a ValueError. An answer whose units cancel is a plain Num.

    Write units like ``kg m/s^2``, ``kg*m/s**2``, ``J/(kg K)``, ``m s^-1`` or ``kilometers``.
    Prefixes such as k, M, m and u (micro) work with the metric ones. Capitals matter: mW is a
    milliwatt and MW a megawatt.

    degC and degF are temperatures, so 20 degC is 293.15 K. The difference of two temperatures is in
    kelvins. Multiplying a temperature turns it into kelvins first.

    Radians and degrees count as plain numbers, so sin(Quantity("30 deg")) is 0.5.

    A Quantity never changes. .value is its number, .unit its unit as text and .dimension what it
    measures. With a Vector as the value, dot and cross work, and q[0] is the first part.

    derivative, partial, gradient, integral and antiderivative work with units. Plots and other
    functions that search for numbers, such as find_root, need plain numbers.

    Examples
    --------
    >>> speed = Quantity("90 km/h")
    >>> speed.to("m/s")
    Quantity('25 m/s')
    >>> speed * Quantity("20 min")
    Quantity('30 km')
    >>> Quantity(70, "kg") * Quantity("9.8 m/s^2")
    Quantity('686 kg m/s^2')
    >>> _.to("N")
    Quantity('686 N')
    >>> Quantity("1 mi") > Quantity("1.6 km")
    True
    >>> Quantity("68 degF").to("degC")
    Quantity('20 degC')
    >>> Quantity("5 m") + Quantity("2 s")
    Traceback (most recent call last):
        ...
    ValueError: can't add s to m: one is a time and the other a length

    A force and a path as vectors, and the work:

    >>> force, path = Quantity([3, 4], "N"), Quantity([10, 0], "m")
    >>> abs(force), force.dot(path).to("J")
    (Quantity('5 N'), Quantity('30 J'))

    The work of a spring that is stretched 10 cm:

    >>> integral(0, Quantity("10 cm"), lambda x: Quantity("2 N/cm")*x).to("J")
    Quantity('1 J')

    The energy of an electron at rest:

    >>> f"{(Quantity(electron_mass) * Quantity(speed_of_light)**2).to('keV'):.6}"
    '510.999 keV'
    """

    __slots__ = ("_value", "_units")

    def __init__(self, value, unit=None):
        if isinstance(value, PhysicalConstant):
            value = Quantity(value(), value.unit)
        if isinstance(value, str):
            try:
                value, own = _read_text(value)
            except ValueError:
                if unit is None:
                    raise
                value, own = Num(value), {}
            if own:
                value = _make(value, own)
        if isinstance(value, (list, tuple)):
            value = Vector(value)                         # a Quantity if its parts have units
        if isinstance(value, Quantity):
            if unit is not None:
                value = value.to(unit)
            self._value, self._units = value._value, value._units
            return
        if not _is_number(value):
            value = _as_infinity(value) or Num(value)
        self._value, self._units = value, read(unit or "")

    # ---- looking inside ----

    @property
    def value(self):
        """The number without its unit: a Num, Vector or Interval."""
        return self._value

    @property
    def unit(self):
        """The unit, as text."""
        return write(self._units)

    @property
    def dimension(self):
        """What it measures, such as 'length/time^2'. Empty for plain numbers and angles."""
        return write({k: p for k, p in zip(KINDS, dimension(self._units)) if p})

    def __len__(self):
        return len(self._value)

    def __getitem__(self, i):
        return _make(self._value[i], self._units)

    def __iter__(self):
        return (_make(part, self._units) for part in self._value)

    # ---- converting ----

    def _in_si(self):
        """The number in kg, m, s, A, K, mol and cd. Call it inside _more_digits()."""
        value = self._value * factor(self._units)
        if is_offset(self._units):
            start = UNITS[next(iter(self._units))].offset
            value += Num(start) if isinstance(start, str) else start()
        return value

    def to(self, unit):
        """The same quantity in another unit.

        Parameters
        ----------
        unit : str
            The new unit.

        Returns
        -------
        Quantity
            In that unit, right to Num.precision digits.

        Raises
        ------
        ValueError
            If the unit measures something else.

        Examples
        --------
        >>> Quantity("1 kWh").to("MJ")
        Quantity('3.6 MJ')
        >>> Quantity("180 deg").to("rad").value == pi()
        True
        """
        new = read(unit)
        if dimension(new) != dimension(self._units):
            raise ValueError(f"can't turn {_named(self._units)} into {_named(new)}: "
                             f"{_two_kinds(self._units, new)}")
        if new == self._units:
            return self
        with _more_digits():
            value = self._in_si()
            if is_offset(new):
                start = UNITS[next(iter(new))].offset
                value -= Num(start) if isinstance(start, str) else start()
            value = value / factor(new)
        return _make(_rounded(value), new)

    def si(self):
        """The same quantity in SI units: N, J, W, Pa, V and so on, or kg, m, s, A, K, mol and cd.

        Returns
        -------
        Quantity
            In SI units.

        Examples
        --------
        >>> (Quantity("2 kg") * Quantity("3 m/s")**2).si()
        Quantity('18 J')
        >>> Quantity("55 mph").si()
        Quantity('24.5872 m/s')
        """
        return self.to(write(si_units(dimension(self._units))))

    def _plain(self):
        """The number, if it has no unit or is an angle."""
        if dimension(self._units) != NOTHING:
            raise TypeError(f"this needs a number without a unit, not one in {self.unit}")
        with _more_digits():
            value = self._in_si()
        return _rounded(value)

    def __float__(self):
        return float(self._plain())

    def __int__(self):
        return int(self._plain())

    def __bool__(self):
        with _more_digits():
            value = self._in_si()
        return any(map(bool, value)) if isinstance(value, Vector) else bool(value)

    # ---- text ----

    def _show(self, value):
        text = str(value)
        if isinstance(value, Num) and not value.is_real():
            text = f"({text})"
        return f"{text} {self.unit}".rstrip()

    def __str__(self):
        return self._show(self._value)

    def __repr__(self):
        if isinstance(self._value, Num):
            return f"Quantity('{self}')"
        return f"Quantity({self._value!r}, '{self.unit}')"

    def __format__(self, spec):
        """f'{q:.3f}' gives 3 decimal places, f'{q:.3}' 3 significant digits."""
        if not spec:
            return str(self)
        if isinstance(self._value, Vector):
            value = "Vector(" + ", ".join(format(part, spec) for part in self._value) + ")"
        else:
            value = format(self._value, spec)
        if isinstance(self._value, Num) and not self._value.is_real():
            value = f"({value})"
        return f"{value} {self.unit}".rstrip()

    # ---- arithmetic ----

    def _other(self, other):
        if isinstance(other, Quantity):
            return other
        if isinstance(other, PhysicalConstant):
            return Quantity(other)
        if _is_number(other):
            return _make(other, {})
        if isinstance(other, (int, float, complex)):
            return _make(Num(other), {})
        return None

    def _with(self, change):
        """The same unit with change(value) as the number. Temperatures turn into kelvins."""
        a = self._kelvins()
        return _make(change(a._value), a._units)

    def _as_variable(self):
        """This in a unit to integrate over or take a derivative by: kelvins, or radians for angles
        and the like."""
        if self._units and dimension(self._units) == NOTHING:
            return _make(self._plain(), {"rad": 1})
        return self._kelvins()

    def _one_of_it(self):
        """1 of that unit. Radians don't show in an integral or derivative, so that is only 1."""
        units = self._as_variable()._units
        return Num(1) if dimension(units) == NOTHING else _make(Num(1), units)

    def _as_letter(self):
        """This as a letter in a formula, or None for a vector."""
        return Expr("q", self) if isinstance(self._value, Num) else None

    def _vector_of(self, parts):
        """Parts, of which this is one, as a Quantity with a Vector. All get the same unit."""
        units = _units_of(self)
        return _make(Vector([_taken_as(part, units, "the parts of a vector need the same kind of "
                                                    "unit") for part in parts]), units)

    def _fitting(self, other, what):
        """other as a Quantity that can be added to this one, or None."""
        other = self._other(other)
        if other is None:
            return None
        if dimension(other._units) != dimension(self._units):
            if not other._units and isinstance(other._value, Num) and not other._value:
                return _make(other._value, si_units(dimension(self._units)))      # 0, as in sum()
            raise ValueError(f"can't {what.format(_named(other._units), _named(self._units))}: "
                             f"{_two_kinds(other._units, self._units)}")
        return other

    def __add__(self, other):
        other = self._fitting(other, "add {} to {}")
        if other is None:
            return NotImplemented
        if is_offset(self._units) and is_offset(other._units):
            raise ValueError("can't add two temperatures. Write what is added in K, "
                             'like Quantity("20 degC") + Quantity("5 K")')
        if is_offset(other._units):
            self, other = other, self
        if self._units == other._units:
            return _make(self._value + other._value, self._units)
        with _more_digits():
            value = self._value + other._in_si() / factor(self._units)
        return _make(_rounded(value), self._units)

    __radd__ = __add__

    def __neg__(self):
        return _make(-self._value, self._units)

    def __pos__(self):
        return self

    def __sub__(self, other):
        other = self._fitting(other, "subtract {} from {}")
        if other is None:
            return NotImplemented
        if is_offset(other._units):                       # a difference, in kelvins
            return self._kelvins() - other._kelvins()
        return self + -other

    def __rsub__(self, other):
        other = self._fitting(other, "subtract {1} from {0}")
        return NotImplemented if other is None else other - self

    def _kelvins(self):
        return self.to("K") if is_offset(self._units) else self

    def _times(self, other, power, multiply):
        """This, multiplied by other to the power 1 or -1."""
        a, b = self._kelvins(), other._kelvins()
        units, scale = dict(a._units), Num(1)
        with _more_digits():
            for symbol, p in b._units.items():
                kind = dimension({symbol: 1})
                same = symbol if symbol in units else next(
                    (s for s in units if kind != NOTHING and dimension({s: 1}) == kind), symbol)
                if same != symbol:                        # 3 m * 2 cm is 0.06 m^2
                    scale *= power_of(factor({symbol: 1}) / factor({same: 1}), p * power)
                units[same] = units.get(same, 0) + p * power
            units = {s: p for s, p in units.items() if p}
            if dimension(units) == NOTHING and (
                    len(units) > 1 or any(dimension({s: 1}) != NOTHING or p != 1
                                          for s, p in units.items())):
                scale, units = scale * factor(units), {}  # 50 Hz * 2 s is 100
            value = multiply(a._value, b._value)
            if scale != 1:
                value = value * scale
        value = _rounded(value)
        return _make(value, units) if units else value

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._times(other, 1, _product)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._times(other, -1, lambda a, b: a / b)

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __pow__(self, power):
        if isinstance(power, Quantity):
            power = power._plain()
        if not isinstance(power, (Fraction, _Dual, Expr)):
            power = Num(power)
        if not isinstance(power, Fraction):
            if dimension(self._units) == NOTHING:
                return self._plain() ** power
            if not isinstance(power, Num):
                raise ValueError(f"a number in {self.unit} can't have a power that changes")
            if not power.is_real():
                raise ValueError("a number with a unit can't have a complex power")
            exact = Fraction(str(power)).limit_denominator(1000)
            if abs(Num(exact.numerator) / exact.denominator - power) > Num("1e-15"):
                raise ValueError("a number with a unit can only have a fraction as its power")
            power = exact
        a = self._kelvins()
        units = {s: p * power for s, p in a._units.items() if power}
        value = power_of(a._value, power)
        return _make(value, units) if units else value

    def __rpow__(self, base):
        return base ** self._plain()

    def __abs__(self):
        return _make(abs(self._kelvins()._value), self._kelvins()._units)

    def dot(self, other):
        """The dot product of two vectors, such as the work of a force along a path.

        Parameters
        ----------
        other : Quantity or Vector
            The other vector.

        Returns
        -------
        Quantity or Num
            A number, with its unit.

        Examples
        --------
        >>> Quantity([1, 2], "N").dot(Quantity([3, 4], "m"))
        Quantity('11 N m')
        """
        return self._times(self._other(other), 1, lambda v, w: v.dot(w))

    def cross(self, other):
        """The cross product of two vectors, such as the torque of a force.

        Parameters
        ----------
        other : Quantity or Vector
            The other vector.

        Returns
        -------
        Quantity or Vector
            A vector, with its unit.

        Examples
        --------
        >>> Quantity([2, 0, 0], "m").cross(Quantity([0, 5, 0], "N"))
        Quantity(Vector(0, 0, 10), 'm N')
        """
        return self._times(self._other(other), 1, lambda v, w: v.cross(w))

    def sqrt(self):
        """The square root. sqrt(q) is the same."""
        if not self._units:
            return self._value.sqrt()
        a = self._kelvins()
        return _make(a._value.sqrt(), {s: Fraction(p) / 2 for s, p in a._units.items()})

    def root(self, n):
        """The n-th root. root(q, n) is the same."""
        a = self._kelvins()
        value = a._value.root(n)
        return _make(value, {s: Fraction(p) / n for s, p in a._units.items()}) if a._units else value

    # ---- comparing ----

    def _both(self, other):
        other = self._fitting(other, "compare {} with {}")
        if other is None:
            return None
        with _more_digits():
            a, b = self._in_si(), other._in_si()
        return _rounded(a), _rounded(b)

    def __eq__(self, other):
        known = self._other(other)
        if known is None:
            return NotImplemented
        if dimension(known._units) != dimension(self._units):
            return False
        a, b = self._both(known)
        return a == b

    def __hash__(self):
        with _more_digits():
            value = self._in_si()
        powers = dimension(self._units)
        return hash(_rounded(value) if powers == NOTHING else (_rounded(value), powers))

    def __lt__(self, other):
        both = self._both(other)
        return NotImplemented if both is None else both[0] < both[1]

    def __le__(self, other):
        both = self._both(other)
        return NotImplemented if both is None else both[0] <= both[1]

    def __gt__(self, other):
        both = self._both(other)
        return NotImplemented if both is None else both[0] > both[1]

    def __ge__(self, other):
        both = self._both(other)
        return NotImplemented if both is None else both[0] >= both[1]


def _of_plain(name):
    """A method like sin, which needs a number without a unit."""
    def method(self):
        return getattr(self._plain(), name)()
    method.__name__ = method.__qualname__ = name
    method.__doc__ = f"{name} of an angle or a plain number. {name}(q) is the same."
    return method


for _name in ("exp", "ln", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
              "asinh", "acosh", "atanh"):
    setattr(Quantity, _name, _of_plain(_name))
del _name


def _log(self, base=10):
    """The logarithm of a plain number. log(q, base) is the same."""
    return self._plain().log(base)


Quantity.log = _log


def _make(value, units):
    """A Quantity from a value and {symbol: power}, without checking them."""
    self = object.__new__(Quantity)
    self._value, self._units = value, units
    return self


def _units_of(value):
    """The units of a Quantity, in kelvins for a temperature."""
    return value._kelvins()._units


def _taken_as(value, units, problem):
    """value as a plain number that counts these units. A 0 doesn't need a unit."""
    if not isinstance(value, Quantity):
        if not units or not isinstance(value, (Expr, _Dual)) and not any(
                value if isinstance(value, Vector) else [value]):
            return value
        value = _make(value, {})
    value = value._kelvins()
    if value._units == units:
        return value._value
    if dimension(value._units) != dimension(units):
        raise ValueError(f"{problem}: {_two_kinds(units, value._units)}")
    with _more_digits():
        number = value._in_si() / factor(units)
    return _rounded(number)


def _product(a, b):
    return b * a if isinstance(b, Vector) and not isinstance(a, Vector) else a * b


def _named(units):
    return write(units) or "a plain number"


_COMMON = {}          # dimension: its name in words
for _unit in UNITS.values():
    if _unit.kind not in ("ratio", "angle", "light", "radioactivity"):
        _COMMON.setdefault(dimension({_unit.symbol: 1}), _unit.kind)
_COMMON[dimension(read("m/s^2"))] = "acceleration"
_COMMON[dimension(read("kg/m^3"))] = "density"
_COMMON[dimension(read("kg m/s"))] = "momentum"
_COMMON[NOTHING] = "plain number"
del _unit


def kind_of(units):
    """What a unit measures, in words: 'speed', or 'mass/time' if that has no name."""
    powers = dimension(units)
    return _COMMON.get(powers) or write({k: p for k, p in zip(KINDS, powers) if p})


def _two_kinds(a, b):
    a, b = kind_of(a), kind_of(b)
    return f"one is {'an' if a[0] in 'aeiou' else 'a'} {a} and the other " \
           f"{'an' if b[0] in 'aeiou' else 'a'} {b}"


def units(search=""):
    """The units that Quantity knows.

    Parameters
    ----------
    search : str, optional
        A part of a name, or what it measures, such as "pressure". Without it you get all of them.

    Returns
    -------
    dict
        For each unit its name, and how large it is. It is empty if nothing fits.

    See Also
    --------
    Quantity : Numbers with units.

    Notes
    -----
    Metric units also take prefixes: q r y z a f p n u m c d da h k M G T P E Z Y R Q, from 10**-30
    to 10**30. So km, mA, GHz and MeV work without being in the list.

    Examples
    --------
    >>> units("speed")
    {'mph': 'mile per hour, 0.44704 m/s', 'kph': 'kilometer per hour, 0.2777777778 m/s', 'knot': 'knot, 0.5144444444 m/s', 'c': 'speed of light, 299792458 m/s'}
    >>> "atm" in units("pressure")
    True
    """
    word = search.lower()
    return {u.symbol: u.about() for u in UNITS.values()
            if word in u.kind or word == u.symbol.lower() or any(word in n.lower() for n in u.names)}
