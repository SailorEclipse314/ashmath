"""One column of a table: values of one kind, with one unit."""

from ..constants.physical import PhysicalConstant
from ..core.fraction import Fraction
from ..core.functions import sqrt
from ..core.num import Num
from ..core.vector import Vector
from ..error_propagation.measurement import Measurement, _of
from ..physics.quantities import Quantity, _make
from ..physics.unit_table import dimension, read, write
from ..statistics import descriptive

__all__ = ["Column"]


def _clean(v):
    """A value for a table: numbers become Nums, and nan is a missing value."""
    if v is None or isinstance(v, (bool, str, Num, Measurement, Quantity)):
        return v
    if isinstance(v, float):
        return Num(v) if v == v else None
    if isinstance(v, (int, Fraction, complex)):
        return Num(v.numerator) / v.denominator if isinstance(v, Fraction) else Num(v)
    if isinstance(v, PhysicalConstant):
        return Measurement(v)
    return v


def _is_plain(v):
    return isinstance(v, Num)


class Column:
    """A list of values with one unit, such as a column of a Table.

    Parameters
    ----------
    values : list
        Numbers, text, True and False, Measurements or Quantities. None is a missing value.
    unit : str, optional
        The unit of the numbers. Values that have a unit are converted to it.
    name : str, optional
        What it is.

    Raises
    ------
    ValueError
        If the units don't fit together.

    See Also
    --------
    Table : Several columns side by side.

    Notes
    -----
    ``+ - * / **`` and comparing work on all values at once, with another column of the same length or a single value. Comparing gives a column of
    True and False, to be used as in ``table[table["x"] > 2]``. Join two of these with ``&`` or ``|``, and turn one around with ``~``. For other functions
    there is .apply.

    Where a value is missing, so is the answer, and a comparison is False. .mean and the like skip it.

    Going through a column gives its values with the unit. .numbers has them without, for functions that need plain numbers. .unit is the unit as
    text and .name the name.

    Examples
    --------
    >>> speed = Column([10, 20, None, 40], "km/h")
    >>> speed.mean()
    Quantity('23.333333333333333333333333333333333333333333333333 km/h')
    >>> Column([18, 36], "km/h").to("m/s")
    <column of 2 in m/s: 5, 10>
    >>> speed > Quantity("5 m/s")
    <column of 4: False, True, False, True>
    >>> 2*speed
    <column of 4 in km/h: 20, 40, missing, 80>
    """

    __slots__ = ("_values", "_units", "_name")
    __hash__ = None

    def __init__(self, values, unit=None, name=None):
        if isinstance(values, Column):
            unit, name, values = unit if unit is not None else values.unit, name or values.name, list(values)
        values = [_clean(v) for v in values]
        units = read(unit) if unit else None
        for v in values:
            if units is None and isinstance(v, (Quantity, Measurement)) and v._units:
                units = v._units
        units = units or {}
        text = write(units)
        for i, v in enumerate(values):
            if isinstance(v, (Quantity, Measurement)):
                if v._units:
                    v = v.to(text)
                    values[i] = v._value if isinstance(v, Quantity) else _of(v._value, {}, v._parts, v._name)
                elif isinstance(v, Quantity):
                    values[i] = v._value
        if units and any(isinstance(v, (str, bool)) for v in values):
            raise ValueError(f"a column of text can't have the unit {text}")
        self._values, self._units, self._name = values, units, name

    @staticmethod
    def _made(values, units, name=None):
        self = object.__new__(Column)
        self._values, self._units, self._name = values, units, name
        return self

    # ---- looking inside ----

    @property
    def name(self):
        """What it is called, or None."""
        return self._name

    @property
    def unit(self):
        """The unit, as text."""
        return write(self._units)

    @property
    def numbers(self):
        """The values as a list without the unit. A Measurement gives only its value, and None is a missing one."""
        return [v._value if isinstance(v, Measurement) else v for v in self._values]

    @property
    def uncertainties(self):
        """The uncertainty of each value as a list of plain numbers, 0 for those without one."""
        return [None if v is None else v.uncertainty if isinstance(v, Measurement) else Num(0) for v in self._values]

    @property
    def kind(self):
        """What it holds: "number", "measurement", "text", "bool", "empty" or "mixed"."""
        kinds = {"measurement" if isinstance(v, Measurement) else "bool" if isinstance(v, bool) else "text" if isinstance(v, str) else "number" if isinstance(v, Num) else "mixed"
                 for v in self._values if v is not None}
        if kinds == {"number", "measurement"}:
            return "measurement"
        return "empty" if not kinds else kinds.pop() if len(kinds) == 1 else "mixed"

    def _full(self, v):
        """A value with its unit."""
        if not self._units or v is None:
            return v
        return _of(v._value, self._units, v._parts, v._name) if isinstance(v, Measurement) else _make(v, self._units)

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return (self._full(v) for v in self._values)

    def __getitem__(self, i):
        if isinstance(i, slice):
            return self._made(self._values[i], self._units, self.name)
        return self._full(self._values[i])

    def _chosen(self, places):
        return self._made([None if i is None else self._values[i] for i in places], self._units, self.name)

    def __repr__(self):
        shown = [_shown(v) for v in self._values[:10]] + ["..."] * (len(self) > 10)
        return f"<column of {len(self)}{' in ' + self.unit if self._units else ''}{': ' if shown else ''}{', '.join(shown)}>"

    # ---- changing ----

    def to(self, unit):
        """The column in another unit.

        Parameters
        ----------
        unit : str
            The new unit.

        Returns
        -------
        Column
            With all values converted.

        Examples
        --------
        >>> Column([1, 2], "h").to("min")
        <column of 2 in min: 60, 120>
        """
        if dimension(read(unit)) != dimension(self._units):
            Quantity(1, self.unit).to(unit)                 # raises the error that names both
        return Column(list(self), unit, self.name) if self._units else Column([None if v is None else Quantity(v).to(unit) for v in self._values], unit, self.name)

    def apply(self, f, unit=None):
        """A function of every value.

        Parameters
        ----------
        f : function
            It gets each value with its unit. Missing ones stay missing.
        unit : str, optional
            The unit of the answers, if they are plain numbers.

        Returns
        -------
        Column
            The answers.

        Examples
        --------
        >>> Column([1, 4, 9], "m^2").apply(sqrt)
        <column of 3 in m: 1, 2, 3>
        """
        return Column([None if v is None else f(v) for v in self], unit, self.name)

    def fill_missing(self, value):
        """The column with this in place of every missing value.

        Parameters
        ----------
        value : number, str or Quantity
            The value.

        Returns
        -------
        Column
            A new one.
        """
        return Column([value if v is None else v for v in self], self.unit or None, self.name)

    # ---- arithmetic ----

    def _by(self, other, work):
        if isinstance(other, (Column, list, tuple, Vector)):
            other = list(other)
            if len(other) != len(self):
                raise ValueError(f"the columns have {len(self)} and {len(other)} values")
            other = [_clean(v) for v in other]
        elif isinstance(other, (int, float, Fraction, Num, Quantity, Measurement, PhysicalConstant)) and not isinstance(other, bool):
            other = [_clean(other)] * len(self)
        else:
            return NotImplemented
        return Column([None if a is None or b is None else work(a, b) for a, b in zip(self, other)])

    def __add__(self, other):
        return self._by(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self._by(other, lambda a, b: b + a)

    def __sub__(self, other):
        return self._by(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._by(other, lambda a, b: b - a)

    def __mul__(self, other):
        return self._by(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._by(other, lambda a, b: b * a)

    def __truediv__(self, other):
        return self._by(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._by(other, lambda a, b: b / a)

    def __pow__(self, other):
        return self._by(other, lambda a, b: a ** b)

    def __rpow__(self, other):
        return self._by(other, lambda a, b: b ** a)

    def __neg__(self):
        return self.apply(lambda v: -v)

    def __abs__(self):
        return self.apply(abs)

    # ---- comparing ----

    def _compared(self, other, test):
        if isinstance(other, (Column, list, tuple, Vector)):
            other = [_clean(v) for v in other]
            if len(other) != len(self):
                raise ValueError(f"the columns have {len(self)} and {len(other)} values")
        else:
            other = [_clean(other)] * len(self)
        return self._made([a is not None and b is not None and bool(test(a, b)) for a, b in zip(self, other)], {})

    def __eq__(self, other):
        return self._compared(other, lambda a, b: a == b)

    def __ne__(self, other):
        return self._compared(other, lambda a, b: a != b)

    def __lt__(self, other):
        return self._compared(other, lambda a, b: a < b)

    def __le__(self, other):
        return self._compared(other, lambda a, b: a <= b)

    def __gt__(self, other):
        return self._compared(other, lambda a, b: a > b)

    def __ge__(self, other):
        return self._compared(other, lambda a, b: a >= b)

    def _yes_or_no(self):
        if not all(isinstance(v, bool) or v is None for v in self._values):
            raise TypeError("& | and ~ are for columns of True and False, like (x > 2) & (y < 3)")
        return [bool(v) for v in self._values]

    def __and__(self, other):
        return self._made([a and b for a, b in zip(self._yes_or_no(), other._yes_or_no())], {}) if isinstance(other, Column) and len(other) == len(self) else NotImplemented

    def __or__(self, other):
        return self._made([a or b for a, b in zip(self._yes_or_no(), other._yes_or_no())], {}) if isinstance(other, Column) and len(other) == len(self) else NotImplemented

    def __invert__(self):
        return self._made([not a for a in self._yes_or_no()], {})

    def __bool__(self):
        raise TypeError("a column has many values, so it isn't simply true or false. Use & and | in place of and and or")

    def is_missing(self):
        """A column that is True where a value is missing.

        Returns
        -------
        Column
            Of True and False.
        """
        return self._made([v is None for v in self._values], {})

    def is_in(self, values):
        """A column that is True where the value is one of these.

        Parameters
        ----------
        values : list
            What to look for.

        Returns
        -------
        Column
            Of True and False.

        Examples
        --------
        >>> Column(["a", "b", "c"]).is_in(["a", "c"])
        <column of 3: True, False, True>
        """
        values = [_clean(v) for v in values]
        return self._made([v is not None and any(v == w for w in values) for v in self], {})

    # ---- summaries: they skip what is missing ----

    def _known(self, what, least=1):
        found = [v for v in self._values if v is not None]
        if any(not isinstance(v, (Num, Measurement)) for v in found):
            raise TypeError(f"{what} needs numbers, but the column{' ' + self.name if self.name else ''} has something else")
        if len(found) < least:
            raise ValueError(f"{what} needs at least {least} value{'s' * (least > 1)} in the column{' ' + self.name if self.name else ''}")
        return found

    def _by_statistics(self, f, least=1, power=1):
        """A summary of the plain numbers, with the unit to this power."""
        answer = f([v._value if isinstance(v, Measurement) else v for v in self._known(f.__name__, least)])
        if not self._units or not power:
            return answer
        if power == 2:
            return answer * self._full(Num(1)) * self._full(Num(1))
        return _make(answer, self._units)

    @property
    def count(self):
        """How many values aren't missing."""
        return sum(v is not None for v in self._values)

    def sum(self):
        """All values together. Of Measurements, it has the right uncertainty.

        Returns
        -------
        Num, Quantity or Measurement
            The sum.
        """
        return self._full(sum(self._known("sum", 0), Num(0)))

    def mean(self):
        """The average. Of Measurements, it has the uncertainty that follows from theirs.

        Returns
        -------
        Num, Quantity or Measurement
            The average.
        """
        found = self._known("mean")
        if self.kind == "measurement":
            return self._full(sum(found, Num(0)) / len(found))
        return self._by_statistics(descriptive.mean)

    def median(self):
        """The middle value.

        Returns
        -------
        Num or Quantity
            The median.
        """
        return self._by_statistics(descriptive.median)

    def quantile(self, p):
        """The value that this part of the others is below.

        Parameters
        ----------
        p : number
            From 0 to 1.

        Returns
        -------
        Num or Quantity
            Like quantile().

        Examples
        --------
        >>> Column([1, 2, 3, 4, 5]).quantile(0.25)
        2
        """
        def quantile(data):
            return descriptive.quantile(data, p)
        return self._by_statistics(quantile)

    def standard_deviation(self):
        """How far the values are from the mean, with n - 1.

        Returns
        -------
        Num or Quantity
            The standard deviation.
        """
        return self._by_statistics(descriptive.standard_deviation, 2)

    def variance(self):
        """The square of the standard deviation.

        Returns
        -------
        Num or Quantity
            The variance.
        """
        return self._by_statistics(descriptive.variance, 2, 2)

    def standard_error(self):
        """The standard uncertainty of the mean, from how much the values differ.

        Returns
        -------
        Num or Quantity
            The standard deviation divided by sqrt(count).
        """
        def standard_error(data):
            return descriptive.standard_deviation(data) / sqrt(len(data))
        return self._by_statistics(standard_error, 2)

    def measurement(self):
        """The mean of repeated readings with its uncertainty, from how much they differ.

        Returns
        -------
        Measurement
            As from Measurement.from_readings.

        Examples
        --------
        >>> Column([1.2, 1.3, 1.1, 1.2], "V").measurement()
        Measurement('1.200 +- 0.041 V')
        """
        self._known("measurement", 2)
        return Measurement.from_readings([v for v in self.numbers if v is not None], self.unit or None, name=self.name)

    def _end(self, best):
        found = [v for v in self._values if v is not None]
        if not found:
            raise ValueError("there are no values")
        return self._full(best(found))

    def min(self):
        """The smallest value, or the first text by the alphabet.

        Returns
        -------
        Num, Quantity, Measurement or str
            It.
        """
        return self._end(min)

    def max(self):
        """The largest value, or the last text by the alphabet.

        Returns
        -------
        Num, Quantity, Measurement or str
            It.
        """
        return self._end(max)

    def counts(self):
        """How often each value is there.

        Returns
        -------
        dict
            From the most frequent one to the rarest.

        Examples
        --------
        >>> Column(["b", "a", "b", None]).counts()
        {'b': 2, 'a': 1}
        """
        found = {}
        for v in self:
            if v is not None:
                found[v] = found.get(v, 0) + 1
        return dict(sorted(found.items(), key=lambda item: -item[1]))

    def unique(self):
        """Every different value once, in the order in which they first come.

        Returns
        -------
        Column
            The values, without missing ones.
        """
        return self._made(list(dict.fromkeys(v for v in self._values if v is not None)), self._units, self.name)


def _shown(v, digits=6):
    """A short text for a value."""
    if v is None:
        return "missing"
    return short_number(v, digits) if isinstance(v, Num) else str(v)


def short_number(v, digits):
    """A real number with at most so many digits, like 0.012 or 1.2e-9. Whole numbers of up to 12 digits stay as they are."""
    text = str(v)
    if not v.is_real() or v.is_integer() and "e" not in text and len(text) <= 12 or not v:
        return text
    top = 0
    while abs(v) >= Num(10) ** (top + 1):
        top += 1
    while abs(v) < Num(10) ** top:
        top -= 1
    scaled = f"{v / Num(10) ** top:.{digits}g}"
    if scaled.lstrip("-") == "10":
        scaled, top = scaled[:-1], top + 1
    if -5 <= top < max(digits, 7):
        return f"{v:.{digits}g}"
    return f"{scaled}e{top}"
