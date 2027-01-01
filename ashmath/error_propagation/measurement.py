"""Numbers with an uncertainty that remember where it comes from."""

from ..calculus.series import inf
from ..constants.physical import PhysicalConstant
from ..core import state
from ..core import functions as _functions
from ..core.fraction import Fraction
from ..core.functions import _SLOPES, sqrt
from ..core.interval import Interval
from ..core.num import Num
from ..core.vector import Vector
from ..physics.quantities import Quantity, _make, _more_digits
from ..physics.unit_table import NOTHING, dimension, factor, is_offset, read, write
from ..statistics.distributions import normal_quantile, t_quantile
from .writing import read_measurement, rounded_parts, shown

__all__ = ["Measurement"]


# ---------------------------------------------------------------------------
# How it works
#
# Every uncertainty begins at a source: one reading, or one constant of nature.
# A source is a random number with the mean 0 and the standard deviation 1. A
# Measurement is
#     value + part_1 * source_1 + part_2 * source_2 + ...
# and a function f turns it into f(value) + f'(value) * part_1 * source_1 + ...
# So x - x is exactly 0, and x + x has twice the uncertainty of x, but x + y
# has less, because the sources of x and y differ. The uncertainty is the root
# of the sum of the squared parts.
# ---------------------------------------------------------------------------

class _Source:
    """Where a part of an uncertainty comes from.

    shape is what its random numbers look like. Sources that were estimated from the same data share
    a pool, and freedom says from how many spare readings (None for very many)."""

    __slots__ = ("name", "shape", "freedom", "pool")

    def __init__(self, name=None, shape="normal", freedom=None, pool=None):
        self.name, self.shape, self.freedom = name, shape, freedom
        self.pool = self if pool is None else pool


_OF_CONSTANTS = {}       # the source of each physical constant, so that electron_mass/electron_mass is 1

_SHAPES = {"uniform": 3, "triangular": 6, "arcsine": 2}        # (half the width)**2 / variance


def _number_and_units(x):
    if isinstance(x, Quantity):
        if not isinstance(x._value, Num):
            raise TypeError("a Measurement is a single number. Make one for each part of a Vector")
        return x._value, x._units
    return Num(x), {}


def _of(value, units, parts, name=None):
    self = object.__new__(Measurement)
    if not value.is_real():
        raise ValueError("a Measurement can't be complex")
    self._value, self._units, self._name = value, units, name
    self._parts = {s: p for s, p in parts.items() if p}
    return self


def _plus(a, x, b, y):
    """x*a + y*b for two dicts of parts."""
    out = {s: p * x for s, p in a.items()}
    for s, p in b.items():
        out[s] = out[s] + p * y if s in out else p * y
    return out


class Measurement(state._Uncertain):
    """A number with an uncertainty, such as 9.81 +- 0.02 m/s^2.

    Parameters
    ----------
    value : str, number, Quantity or PhysicalConstant
        Text with everything, like ``"9.81 +- 0.02 m/s^2"`` or ``"9.81(2) m/s^2"``, or only the number.
    uncertainty : number, str or Quantity, optional
        The standard uncertainty: the true value is about 68% sure to be this close. Text like ``"2%"``
        is a part of the value. 0 if you leave it out.
    unit : str, optional
        The unit of both numbers. For something that has a unit already, this converts it.
    name : str, optional
        What was measured, for .budget().

    Raises
    ------
    ValueError
        If the text can't be read, the uncertainty is below 0, or the units don't fit together.

    See Also
    --------
    correlated_measurements : Several numbers whose errors belong together.
    propagate_errors : The uncertainty of the answer of any function.
    weighted_mean : Puts several measurements of the same thing together.
    Quantity : Numbers with units but without an uncertainty.

    Notes
    -----
    Calculate with it as with any number: ``+ - * / **``, abs, sqrt, sin, exp and so on, and also special
    functions such as gamma and erf. The uncertainty follows by the usual rule, from the derivatives.
    That's right if the function is nearly straight over the size of the uncertainty. If it isn't, use
    propagate_randomly.

    A Measurement remembers where its uncertainty comes from. So ``x - x`` is exactly 0, and x and
    ``x**2`` are correlated. Two that you write separately are independent, even with the same numbers.

    .value and .uncertainty are plain Nums, .unit is the unit as text and .relative the uncertainty divided
    by the value. An f-string takes the digits of the uncertainty: ``f"{m:.1}"``. ``<`` and ``>`` only
    compare the values. Use .sigmas_from to see if a difference means anything.

    A physical constant brings its own uncertainty along. Different ones count as independent, although
    some come from the same experiments.

    Examples
    --------
    >>> length, time = Measurement("1.204 +- 0.003 m"), Measurement("2.202 +- 0.008 s")
    >>> g = 4*pi()**2 * length/time**2
    >>> g
    Measurement('9.803 +- 0.075 m/s^2')
    >>> g.relative
    0.0076814754711153684546551914832857091475300439948048
    >>> length - length
    Measurement('0 m')

    What the uncertainty consists of, and how to write it in a report:

    >>> print(f"{g:.1}", g.report("()"), g.report("latex"), sep="   ")
    9.80 +- 0.08 m/s^2   9.803(75) m/s^2   9.803 \\pm 0.075\\,\\mathrm{m}/\\mathrm{s}^{2}
    >>> g.sigmas_from("9.81 m/s^2") < 1
    True

    Constants of nature:

    >>> (Measurement(electron_mass)*speed_of_light**2).to("keV")
    Measurement('510.99895069 +- 0.00000016 keV')
    """

    __slots__ = ("_value", "_units", "_parts", "_name")

    def __init__(self, value, uncertainty=None, unit=None, name=None):
        parts, units, source = {}, None, None
        if isinstance(value, PhysicalConstant):
            constant = value
            units = read(constant.unit or "")
            value, off = constant.value, constant._gap
            source = _OF_CONSTANTS.setdefault(constant.name, _Source(constant.name))
            parts = {source: off}
        elif isinstance(value, Measurement):
            value, units, parts = value._value, value._units, value._parts
        elif isinstance(value, str):
            found = read_measurement(value)
            if found:
                value, off, units = found
                parts = {_Source(name): off}
            else:
                try:
                    value, units = _number_and_units(Quantity(value))
                except ValueError:
                    value, units = Num(value), {}
        elif hasattr(value, "error") and hasattr(value, "count"):          # a MonteCarloEstimate
            value, units, parts = value.value, {}, {_Source(name): value.error}
        else:
            value, units = _number_and_units(value)
        if not value.is_real():
            raise ValueError("a Measurement can't be complex")
        if unit is not None and not units:
            units = read(unit)
        if uncertainty is not None:
            if parts and any(parts.values()):
                raise ValueError("there are two uncertainties")
            parts = {_Source(name): _uncertainty(uncertainty, value, units)}
        made = _of(value, units, parts, name)
        if unit is not None:
            made = made.to(unit)
        self._value, self._units, self._parts, self._name = made._value, made._units, made._parts, name

    @classmethod
    def from_readings(cls, readings, unit=None, resolution=None, instrument=None, name=None):
        """The mean of repeated readings, with its uncertainty.

        Parameters
        ----------
        readings : list of number or Quantity
            What you read each time, at least 2.
        unit : str, optional
            The unit of the numbers.
        resolution : number, optional
            The smallest step that the display shows. The rounding adds this divided by sqrt(12).
        instrument : number, optional
            The standard uncertainty of the instrument itself. More readings don't make it smaller.
        name : str, optional
            What was measured.

        Returns
        -------
        Measurement
            The mean. .interval knows how few readings there were.

        Examples
        --------
        >>> m = Measurement.from_readings([20.1, 20.3, 19.9, 20.2, 20.0], "degC", resolution=0.1)
        >>> m
        Measurement('20.100 +- 0.076 degC')
        >>> [round(end.value, 2) for end in m.interval(0.95)]
        [19.91, 20.29]
        """
        from ..statistics.descriptive import mean, standard_deviation
        readings = list(readings)
        if readings and isinstance(readings[0], Quantity):
            unit = unit or readings[0].unit
            readings = [Quantity(r).to(unit).value for r in readings]
        if len(readings) < 2:
            raise ValueError("from_readings needs at least 2 readings to see how much they differ")
        units, label = read(unit or ""), name or "readings"
        parts = {_Source(label, freedom=len(readings) - 1): standard_deviation(readings) / sqrt(len(readings))}
        if resolution is not None:
            parts[_Source(f"{label}: resolution", "uniform")] = _uncertainty(resolution, Num(0), units) / sqrt(12)
        if instrument is not None:
            parts[_Source(f"{label}: instrument")] = _uncertainty(instrument, Num(0), units)
        return _of(mean(readings), units, parts, name)

    @classmethod
    def between(cls, low, high, shape="uniform", unit=None, name=None):
        """A number that you only know the limits of.

        Parameters
        ----------
        low, high : number or Quantity
            The limits.
        shape : str
            "uniform" if every value between them is as likely, "triangular" if the middle is likelier, and
            "arcsine" if the ends are, as for something that swings back and forth.
        unit : str, optional
            The unit of the numbers.
        name : str, optional
            What it is.

        Returns
        -------
        Measurement
            The middle, with the standard deviation of that distribution.

        Examples
        --------
        >>> Measurement.between(9, 11, unit="V")
        Measurement('10.00 +- 0.58 V')
        """
        if shape not in _SHAPES:
            raise ValueError('shape must be "uniform", "triangular" or "arcsine"')
        low, high = Quantity(low, unit), Quantity(high, unit)
        high = high.to(low.unit)
        a, b = low._value, high._value
        if not a < b:
            raise ValueError("low must be below high")
        return _of((a + b) / 2, low._units, {_Source(name, shape): (b - a) / 2 / sqrt(_SHAPES[shape])}, name)

    # ---- looking inside ----

    @property
    def value(self):
        """The number, without its uncertainty and unit."""
        return self._value

    @property
    def uncertainty(self):
        """The standard uncertainty, a plain number in the same unit."""
        if len(self._parts) == 1:
            return abs(next(iter(self._parts.values())))
        return sqrt(sum((p * p for p in self._parts.values()), Num(0)))

    @property
    def unit(self):
        """The unit, as text."""
        return write(self._units)

    @property
    def relative(self):
        """The uncertainty divided by the value. Temperatures count from absolute zero."""
        a = self._kelvins()
        return a.uncertainty / abs(a._value)

    @property
    def quantity(self):
        """The value with its unit but without the uncertainty: a Quantity, or a Num if it has no unit."""
        return _make(self._value, self._units) if self._units else self._value

    @property
    def degrees_of_freedom(self):
        """How many spare readings the uncertainty comes from, by the formula of Welch and Satterthwaite. inf if it was given."""
        pools = {}
        for s, p in self._parts.items():
            if s.freedom is not None:
                pools[s.pool] = pools.get(s.pool, Num(0)) + p * p
        freedom = {s.pool: s.freedom for s in self._parts}
        left = sum((square ** 2 / freedom[pool] for pool, square in pools.items()), Num(0))
        return self.uncertainty ** 4 / left if left else inf

    def budget(self):
        """Which part of the uncertainty comes from where.

        Returns
        -------
        list of tuple
            (name, uncertainty from this alone, share of the variance in percent), the largest first. What has no name is called "unnamed".
            Parts with the same name are put together.

        Examples
        --------
        >>> U, I = Measurement("5.00 +- 0.02 V", name="voltage"), Measurement("0.100 +- 0.003 A", name="current")
        >>> for name, part, percent in (U/I).to("ohm").budget():
        ...     print(name, round(part, 3), round(percent, 1))
        current 1.5 98.3
        voltage 0.2 1.7
        """
        squares = {}
        for s, p in self._parts.items():
            name = s.name or "unnamed"
            squares[name] = squares.get(name, Num(0)) + p * p
        total = sum(squares.values(), Num(0))
        return [(name, sqrt(v), 100 * v / total) for name, v in sorted(squares.items(), key=lambda item: item[1], reverse=True)]

    def interval(self, level="0.95"):
        """The two ends between which the true value is with this chance.

        Parameters
        ----------
        level : number
            The chance, between 0 and 1.

        Returns
        -------
        tuple of Quantity or Num
            The two ends. With few readings they are further apart, by Student's t distribution.

        Examples
        --------
        >>> [round(end, 3) for end in Measurement("10.0 +- 0.1").interval(0.95)]
        [9.804, 10.196]
        """
        level = Num(level)
        if not 0 < level < 1:
            raise ValueError("the level must be between 0 and 1")
        chance, freedom = (1 - level) / 2, self.degrees_of_freedom
        k = t_quantile(chance, freedom, upper=True) if isinstance(freedom, Num) else normal_quantile(chance, upper=True)
        ends = self._value - k * self.uncertainty, self._value + k * self.uncertainty
        return tuple(_make(end, self._units) for end in ends) if self._units else ends

    def sigmas_from(self, other):
        """How far this is from another value, counted in standard uncertainties of the difference.

        Parameters
        ----------
        other : Measurement, Quantity, number or str
            The other value.

        Returns
        -------
        Num
            Below 2 the two agree, and above 5 they don't. It takes into account if they are correlated.

        Raises
        ------
        ValueError
            If the units don't fit, or neither has an uncertainty.

        Examples
        --------
        >>> Measurement("9.80 +- 0.03").sigmas_from("9.86 +- 0.04")
        1.2
        """
        gap = self - Measurement(other)
        if not gap._parts:
            if not gap._value:
                return Num(0)
            raise ValueError("the difference has no uncertainty")
        return abs(gap._value) / gap.uncertainty

    # ---- text ----

    def report(self, style="+-", digits=2):
        """The text for a report, rounded so that only digits that mean something are left.

        Parameters
        ----------
        style : str
            "+-", "±", "()" or "latex". In 9.81(2) the number in brackets counts the last digits.
        digits : int or "pdg"
            How many digits of the uncertainty to keep. "pdg" is the rule of the Particle Data Group: two if they are 10 to 35, and else one.

        Returns
        -------
        str
            The text.

        Examples
        --------
        >>> m = Measurement("0.0123456 +- 0.0000871 m")
        >>> m.report(), m.report("()", 1), m.report("±", "pdg")
        ('0.012346 +- 0.000087 m', '0.01235(9) m', '0.01235 ± 0.00009 m')
        """
        if style != "latex":
            return shown(self._value, self.uncertainty, self.unit, digits, style)
        a, b, ten = rounded_parts(self._value, self.uncertainty, digits)
        text = a if b == "0" else f"{a} \\pm {b}"
        if ten:
            text = f"({text}) \\times 10^{{{ten}}}"
        elif self._units and is_offset(self._units) and b != "0":
            text = f"({text})"
        return text + (rf"\,{unit_as_latex(self._units)}" if self._units else "")

    def __str__(self):
        return self.report()

    def __repr__(self):
        return f"Measurement('{self}')"

    def __format__(self, spec):
        """f'{m:.1}' shows one digit of the uncertainty."""
        if not spec:
            return str(self)
        digits = spec[1:] if spec[0] == "." else ""
        if not digits.isdigit():
            raise ValueError("a Measurement takes the digits of the uncertainty, like f'{m:.2}'")
        return self.report(digits=int(digits))

    # ---- converting ----

    def to(self, unit):
        """The same measurement in another unit.

        Parameters
        ----------
        unit : str
            The new unit.

        Returns
        -------
        Measurement
            In that unit.

        Examples
        --------
        >>> Measurement("20.0 +- 0.5 degC").to("K")
        Measurement('293.15 +- 0.50 K')
        """
        new = Quantity(self._value, self.unit).to(unit)
        if new._units == self._units:
            return self
        scale = factor(self._units) / factor(new._units)
        return _of(new._value, new._units, {s: p * scale for s, p in self._parts.items()}, self._name)

    def si(self):
        """The same measurement in SI units."""
        return self.to(Quantity(self._value, self.unit).si().unit)

    def named(self, name):
        """The same measurement as one thing with this name in a .budget().

        Parameters
        ----------
        name : str
            The name.

        Returns
        -------
        Measurement
            A new one. It is independent of everything that this one was made from.

        Examples
        --------
        >>> box = (Measurement("2.0 +- 0.1")*Measurement("3.0 +- 0.1")).named("base")
        >>> [part[0] for part in (box*Measurement("1.0 +- 0.1", name="height")).budget()]
        ['height', 'base']
        """
        freedom = self.degrees_of_freedom
        source = _Source(name, freedom=freedom if isinstance(freedom, Num) else None)
        return _of(self._value, self._units, {source: self.uncertainty}, name)

    def _kelvins(self):
        return self.to("K") if is_offset(self._units) else self

    def _plain(self):
        """This as a number without a unit."""
        if not self._units:
            return self
        if dimension(self._units) != NOTHING:
            raise TypeError(f"this needs a number without a unit, not one in {self.unit}")
        scale = factor(self._units)
        with _more_digits():
            value = self._value * scale
        return _of(value + 0, {}, {s: p * scale for s, p in self._parts.items()})

    def _as_letter(self):
        return None

    def __float__(self):
        return float(self._plain()._value)

    def __bool__(self):
        return bool(self._value) or bool(self._parts)

    # ---- arithmetic ----

    @staticmethod
    def _other(other):
        if isinstance(other, Measurement):
            return other
        if isinstance(other, (PhysicalConstant, Num, int, float, Fraction)) or isinstance(other, Quantity) and isinstance(other._value, Num):
            if isinstance(other, Fraction):
                other = Num(other.numerator) / other.denominator
            return Measurement(other)
        return None

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        a, b = self.quantity, other.quantity
        total = a + b
        units = total._units if isinstance(total, Quantity) else {}
        return _of(_value_of(total), units, _plus(self._parts, _ratio(self._units, units), other._parts, _ratio(other._units, units)))

    def __radd__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other + self

    def __neg__(self):
        return _of(-self._value, self._units, {s: -p for s, p in self._parts.items()})

    def __pos__(self):
        return self

    def __sub__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        gap = self.quantity - other.quantity
        units = gap._units if isinstance(gap, Quantity) else {}
        return _of(_value_of(gap), units, _plus(self._parts, _ratio(self._units, units), other._parts, -_ratio(other._units, units)))

    def __rsub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other - self

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        a, b = self._kelvins(), other._kelvins()
        found = a.quantity * b.quantity
        by_a, by_b = _value_of(a._one() * b.quantity), _value_of(a.quantity * b._one())
        return _of(_value_of(found), _units_in(found), _plus(a._parts, by_a, b._parts, by_b))

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        a, b = self._kelvins(), other._kelvins()
        found = a.quantity / b.quantity
        value = _value_of(found)
        return _of(value, _units_in(found), _plus(a._parts, _value_of(a._one() / b.quantity), b._parts, -value / b._value))

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __pow__(self, power):
        exact = power if isinstance(power, Fraction) else None
        power = self._other(power)
        if power is None:
            return NotImplemented
        power = power._plain()
        if not power._parts:
            a = self._plain() if dimension(self._units) == NOTHING else self._kelvins()
            found = a.quantity ** (exact if exact is not None and a._units else power._value)
            value, n = _value_of(found), power._value
            if not value.is_real():
                raise ValueError("a Measurement can't be complex")
            if a._value:
                slope = n * value / a._value
            elif n == 1 or not n:
                slope = n
            elif n > 1:
                slope = Num(0)
            else:
                raise ZeroDivisionError("this power of 0 has no slope, so its uncertainty is unknown")
            return _of(value, _units_in(found), {s: p * slope for s, p in a._parts.items()})
        a = self._plain()
        if a._value < 0 or not a._value and a._parts:
            raise ValueError("a power with an uncertainty needs a positive base")
        value = a._value ** power._value
        if not a._value:
            return _of(value, {}, {})
        return _of(value, {}, _plus(a._parts, power._value * value / a._value, power._parts, value * a._value.ln()))

    def __rpow__(self, base):
        base = self._other(base)
        return NotImplemented if base is None else base ** self

    def __abs__(self):
        a = self._kelvins()
        return -a if a._value < 0 else a

    def _one(self):
        return _make(Num(1), self._units) if self._units else Num(1)

    def sqrt(self):
        """The square root. sqrt(m) is the same."""
        return self ** Fraction(1, 2)

    def root(self, n):
        """The n-th root. root(m, n) is the same."""
        return self ** Fraction(1, n)

    def log(self, base=10):
        """The logarithm of a plain number. log(m, base) is the same."""
        return self.ln() / Num(base).ln()

    # ---- comparing: only the values ----

    def _both(self, other):
        other = self._other(other)
        return None if other is None else (self.quantity, other.quantity)

    def __eq__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        if dimension(self._units) != dimension(other._units):
            return False
        gap = self - other
        return not gap._value and not gap._parts

    def __hash__(self):
        return hash((self.quantity, frozenset(self._parts))) if self._parts else hash(self.quantity)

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


def _uncertainty(x, value, units):
    """An uncertainty that the user gave, as a plain number in these units."""
    if isinstance(x, str) and x.strip().endswith("%"):
        off = Num(x.strip()[:-1].strip()) * abs(value) / 100
    else:
        x = Quantity(x)
        if x._units:
            if dimension(x._units) != dimension(units):
                raise ValueError(f"the uncertainty is in {x.unit}, and the value in {write(units) or 'no unit'}")
            off = x._value * factor(x._units) / factor(units)
        else:
            off = x._value
    if not isinstance(off, Num) or not off.is_real() or off < 0:
        raise ValueError("an uncertainty must be a number that is 0 or more")
    return off


def _value_of(x):
    return x._value if isinstance(x, Quantity) else x


def _units_in(x):
    return x._units if isinstance(x, Quantity) else {}


def _ratio(units, new):
    return Num(1) if units == new or not units and not new else factor(units) / factor(new)


def _with_slope(name):
    """A method like sin, for a number without a unit."""
    rule, function = _SLOPES[name], getattr(_functions, name)

    def method(self):
        a = self._plain()
        y = function(a._value)
        if not y.is_real():
            raise ValueError(f"{name} of {a._value} is complex, and a Measurement can't be")
        if not a._parts:
            return _of(y, {}, {})
        slope = rule(a._value, y)
        return _of(y, {}, {s: p * slope for s, p in a._parts.items()})
    method.__name__ = method.__qualname__ = name
    method.__doc__ = f"{name} of an angle or a plain number. {name}(m) is the same."
    return method


for _name in _SLOPES:
    if _name != "sqrt":
        setattr(Measurement, _name, _with_slope(_name))
del _name


def unit_as_latex(units):
    """{'m': 1, 's': -2} as LaTeX."""
    def part(symbol, power):
        name = {"%": r"\%", "deg": r"^{\circ}", "degC": r"^{\circ}\mathrm{C}", "degF": r"^{\circ}\mathrm{F}", "ohm": r"\Omega"}.get(symbol)
        if name is None:
            prefix = r"\mu " if symbol.startswith("u") and len(symbol) > 1 and symbol not in ("u", "us_gal") else ""
            name = prefix + rf"\mathrm{{{(symbol[1:] if prefix else symbol).replace('_', ' ')}}}"
            if symbol.endswith("ohm"):
                name = (prefix or rf"\mathrm{{{symbol[:-3]}}}") + r"\Omega"
        return name if power == 1 else f"{name}^{{{power}}}"
    top = [part(s, p) for s, p in units.items() if p > 0]
    bottom = [(s, p) for s, p in units.items() if p < 0]
    if not top or len(bottom) > 1:
        return r"\,".join(top + [part(s, p) for s, p in bottom])
    return r"\,".join(top) + "".join("/" + part(s, -p) for s, p in bottom)
