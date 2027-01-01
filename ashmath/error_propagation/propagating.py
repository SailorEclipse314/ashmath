"""The uncertainty of the answer of any function: with derivatives, or with random numbers."""

from ..core.compiled import _compiled
from ..core.dual import _Dual
from ..core.float_functions import floor, fsum, pi as _pi, sin as _sin, sqrt as _root
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.randomness import Random
from ..core.state import _Uncertain, _WithUnits
from ..core.vector import Vector
from ..calculus.derivatives import _nudged, _slope_of
from ..physics.quantities import Quantity, _make
from ..physics.unit_table import NOTHING, dimension, factor
from .measurement import Measurement, _of, _units_in, _value_of

__all__ = ["propagate_errors", "propagate_randomly", "RandomPropagation"]


def _with_parts(y, slopes, inputs):
    """The answer y as a Measurement. The slopes are plain numbers, by the inputs in their own unit."""
    parts = {}
    for slope, m in zip(slopes, inputs):
        for s, p in m._kelvins()._parts.items():
            parts[s] = parts.get(s, Num(0)) + slope * p
    return _of(_value_of(y), _units_in(y), parts)


def _in_unit_of(x, y):
    """The number of x in the unit of y."""
    return _value_of(x) * factor(_units_in(x)) / factor(_units_in(y)) if _units_in(x) != _units_in(y) else _value_of(x)


def _slope_in(y, tag, value, answer):
    """The derivative part of y in the unit of the answer, for an input that changes by 1 of its own unit."""
    slope = y._with(lambda v: _slope_of(v, tag)) if isinstance(y, _WithUnits) else _slope_of(y, tag)
    slope = _in_unit_of(slope, answer)
    angle = _units_in(value) and dimension(_units_in(value)) == NOTHING
    return slope * factor(value._units) if angle else slope          # it was worked out by radians


def _of_function(f, args, kwargs):
    """A special function of Measurements: its slopes come from the values on both sides."""
    shape = list(args) + list(kwargs.values())
    where = [i for i, x in enumerate(shape) if isinstance(x, _Uncertain)]
    inputs = [shape[i]._plain() for i in where]

    def call(values):
        filled = list(shape)
        for i, v in zip(where, values):
            filled[i] = v
        return f(*filled[:len(args)], **dict(zip(kwargs, filled[len(args):])))
    values = [m._value for m in inputs]
    y = call(values)
    if not isinstance(y, Num):
        raise TypeError(f"{f.__name__} doesn't give a number, so it can't have an uncertainty")
    slopes = []
    for i, m in enumerate(inputs):
        slope = Num(0)
        if m._parts:
            _Dual.count += 1
            found = call(values[:i] + [_Dual(_Dual.count, values[i], Num(1))] + values[i + 1:])
            slope = found.eps if isinstance(found, _Dual) else Num(0)
        slopes.append(slope)
    return _with_parts(y, slopes, inputs)


def _by_steps(f, values, inputs, k, answers):
    """The slopes for functions that only take plain numbers, from one standard uncertainty above and below."""
    gap = inputs[k]._kelvins().uncertainty
    ends = []
    for sign in (1, -1):
        moved = list(values)
        moved[k] = _shifted(values[k], sign * gap)
        ends.append(_listed(f(*moved)))
    return [_in_unit_of((a - b) / (2 * gap), y) for a, b, y in zip(*ends, answers)]


def _shifted(value, gap):
    return _make(value._value + gap, value._units) if isinstance(value, Quantity) else value + gap


def _listed(y):
    """The numbers of an answer, which can be a list, Vector or Matrix."""
    if isinstance(y, Quantity) and isinstance(y._value, Vector):
        return list(y)
    if isinstance(y, Matrix):
        return [c for row in y.entries for c in row]
    if isinstance(y, (list, tuple, Vector)):
        return [c for part in y for c in _listed(part)]
    return [y if isinstance(y, (_WithUnits, Num, _Dual)) else Num(y)]


def _same_form(y, numbers):
    """The list of Measurements in the form of the answer y. Vectors become tuples."""
    if isinstance(y, Matrix):
        return [[next(numbers) for _ in row] for row in y.entries]
    if isinstance(y, (list, tuple, Vector)):
        parts = [_same_form(part, numbers) for part in y]
        return parts if isinstance(y, list) else tuple(parts)
    if isinstance(y, Quantity) and isinstance(y._value, Vector):
        return tuple(next(numbers) for _ in y)
    return next(numbers)


def _checked(f, inputs, what):
    if not callable(f):
        raise TypeError(f"{what} needs a function first")
    if not inputs:
        raise ValueError(f"{what} needs the inputs of the function")
    return [m if isinstance(m, Measurement) else Measurement(m) for m in inputs]


def propagate_errors(f, *inputs):
    """The answer of a function with its uncertainty.

    Parameters
    ----------
    f : function
        Any function. It gets plain numbers, or Quantities for inputs with a unit, so it can use find_root,
        integral, solve and everything else.
    *inputs : Measurement, number or str
        What it is called with.

    Returns
    -------
    Measurement or tuple or list
        The answer. If f gives several numbers, you get a Measurement for each, and they know how they are correlated.

    Raises
    ------
    ValueError
        If the answer is complex.

    See Also
    --------
    propagate_randomly : For functions that are far from straight, or large uncertainties.
    Measurement : You can often calculate with these directly.

    Notes
    -----
    It uses the derivative by every input: the squared uncertainty is the sum of (derivative * uncertainty)**2, with
    more terms for inputs that are correlated. If f can't be differentiated, for example because it uses Python's math
    module, it takes the values one standard uncertainty above and below instead.

    Examples
    --------
    The root of x**3 + a*x = b:

    >>> a, b = Measurement("2.00 +- 0.05"), Measurement("5.0 +- 0.1")
    >>> propagate_errors(lambda a, b: find_root(lambda x: x**3 + a*x - b, 1), a, b)
    Measurement('1.328 +- 0.016')

    Two answers, which belong together:

    >>> r, angle = propagate_errors(lambda x, y: (sqrt(x*x + y*y), atan2(y, x)), "3.0 +- 0.1", "4.0 +- 0.2")
    >>> r, angle
    (Measurement('5.00 +- 0.17'), Measurement('0.927 +- 0.029'))
    >>> round(measurement_correlation(r, angle), 3)
    0.584
    """
    inputs = _checked(f, inputs, "propagate_errors")
    values = [m._kelvins().quantity for m in inputs]
    y = f(*values)
    answers = [a._kelvins() if isinstance(a, Quantity) else a for a in _listed(y)]
    slopes = []                                            # by each input, those of every answer
    for k, m in enumerate(inputs):
        if not m._parts:
            slopes.append([Num(0)] * len(answers))
            continue
        try:
            _Dual.count += 1
            tag = _Dual.count
            found = _listed(f(*[_nudged(v, tag) if i == k else v for i, v in enumerate(values)]))
            slopes.append([_slope_in(c, tag, values[k], y) for c, y in zip(found, answers)])
        except (TypeError, AttributeError, ValueError, ArithmeticError):
            slopes.append(_by_steps(f, values, inputs, k, answers))
    made = iter([_with_parts(c, [column[i] for column in slopes], inputs) for i, c in enumerate(answers)])
    return _same_form(y, made)


# ---------------------------------------------------------------------------
# With random numbers
#
# Every source gets a random number of its own shape. If it was estimated from
# n + 1 readings, Student's t distribution takes the place of the normal one. All
# sources of one pool then share the random number that says how wrong the
# estimate of the size was.
# ---------------------------------------------------------------------------

def _draw(chance, source, stretch):
    if source.shape == "uniform":
        return _root(3) * chance.uniform(-1, 1)
    if source.shape == "triangular":
        return _root(6) * chance.triangular(-1, 1)
    if source.shape == "arcsine":
        return _root(2) * _sin(chance.uniform(-_pi, _pi))
    x = chance.gauss(0, 1)
    if source.freedom is not None:
        if source.pool not in stretch:
            n = float(source.freedom)
            stretch[source.pool] = _root(n / (2 * chance.gammavariate(n / 2, 1)))
        x *= stretch[source.pool]
    return x


class RandomPropagation:
    """How the answers of a function are spread. This is what propagate_randomly returns.

    Parameters
    ----------
    values : list of float
        The answers for random inputs.
    unit : str
        Their unit.

    See Also
    --------
    propagate_randomly : How to get one.

    Notes
    -----
    .values is the list of answers in order of size and .unit their unit.

    Examples
    --------
    >>> spread = propagate_randomly(lambda x: x**2, "0.0 +- 1.0", count=20000, seed=1)
    >>> 0.95 < spread.mean < 1.05, 0.4 < spread.median < 0.5
    (True, True)
    """

    def __init__(self, values, unit=""):
        self.values, self.unit = sorted(float(v) for v in values), unit
        if len(self.values) < 2:
            raise ValueError("this needs at least 2 values")

    @property
    def mean(self):
        """The average, a plain number."""
        return Num(fsum(self.values) / len(self.values))

    @property
    def uncertainty(self):
        """The standard deviation, a plain number."""
        m = fsum(self.values) / len(self.values)
        return Num(_root(fsum((v - m) ** 2 for v in self.values) / (len(self.values) - 1)))

    @property
    def median(self):
        """The middle one, a plain number."""
        n = len(self.values)
        return Num((self.values[(n - 1) // 2] + self.values[n // 2]) / 2)

    @property
    def measurement(self):
        """The mean and the standard deviation as a Measurement. It isn't correlated with the inputs."""
        return Measurement(self.mean, self.uncertainty, self.unit or None)

    def interval(self, level="0.95", shortest=False):
        """The two ends that this part of the answers lies between.

        Parameters
        ----------
        level : number
            The part, between 0 and 1.
        shortest : bool
            By default as many are below as above. With True you get the shortest such interval.

        Returns
        -------
        tuple of Quantity or Num
            The two ends.

        Examples
        --------
        >>> spread = RandomPropagation([0, 0, 1, 1, 2, 3, 5, 8, 13, 21])
        >>> spread.interval(0.8), spread.interval(0.8, shortest=True)
        ((0, 13), (0, 8))
        """
        level, n = float(level), len(self.values)
        if not 0 < level < 1:
            raise ValueError("the level must be between 0 and 1")
        inside = min(max(round(level * n), 1), n - 1)
        if shortest:
            low = min(range(n - inside + 1), key=lambda i: self.values[i + inside - 1] - self.values[i])
            high = low + inside - 1
        else:
            low = floor((n - inside) / 2)
            high = low + inside - 1
        ends = Num(self.values[low]), Num(self.values[high])
        return tuple(Quantity(end, self.unit) for end in ends) if self.unit else ends

    def __repr__(self):
        return f"<{self.measurement} from {len(self.values)} random inputs>"


def propagate_randomly(f, *inputs, count=10000, seed=None):
    """The answer of a function with its uncertainty, from random inputs.

    Parameters
    ----------
    f : function
        Any function that gives a number. It gets plain numbers, or Quantities for inputs with a unit.
    *inputs : Measurement, number or str
        What it is called with. They can be correlated.
    count : int
        How often it is called.
    seed : int, optional
        With the same seed you get the same random numbers.

    Returns
    -------
    RandomPropagation
        All the answers, with .mean, .uncertainty, .median and .interval(level).

    Raises
    ------
    ValueError
        If the answer isn't always a real number, or count is below 2.

    See Also
    --------
    propagate_errors : Quicker, and exact if f is straight.
    monte_carlo_mean : The average of a function of random numbers.

    Notes
    -----
    This is right for every function and any size of the uncertainties, up to random errors of about 1/sqrt(count).
    The inputs are normal, or have the shape from Measurement.between. Those from Measurement.from_readings have Student's t
    distribution, which is wider if there were few readings. It works with 15 digits.

    Examples
    --------
    A ratio with a badly known bottom isn't spread evenly around its value:

    >>> spread = propagate_randomly(lambda x, y: x/y, "10.0 +- 0.5", "2.0 +- 0.4", count=20000, seed=3)
    >>> low, high = spread.interval(0.95)
    >>> 5 - low < high - 5
    True
    """
    inputs = _checked(f, inputs, "propagate_randomly")
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("count must be a whole number, 2 or more")
    chance, sources = Random(seed), {}
    for m in inputs:
        for s in m._parts:
            sources.setdefault(s, len(sources))
    inputs = [m._kelvins() for m in inputs]
    middles = [float(m._value) for m in inputs]
    parts = [[(sources[s], float(p)) for s, p in m._parts.items()] for m in inputs]
    plain = not any(m._units for m in inputs)
    old, values, unit = Num.precision, [], None
    Num.precision = 16
    try:
        call = _compiled(f, len(inputs)) if plain else f
        for _ in range(count):
            stretch = {}
            drawn = [_draw(chance, s, stretch) for s in sources]
            x = [Num(a + fsum(p * drawn[i] for i, p in part)) for a, part in zip(middles, parts)]
            if not plain:
                x = [_make(v, m._units) if m._units else v for v, m in zip(x, inputs)]
            y = call(*x)
            if isinstance(y, Quantity):
                unit = unit or y.unit
                y = y.to(unit)._value
            y = y if isinstance(y, Num) else Num(y)
            if not y.is_real():
                raise ValueError(f"the function has no real value at {', '.join(f'{float(m):.6g}' for m in x if not isinstance(m, Quantity)) or 'some input'}")
            values.append(float(y))
    finally:
        Num.precision = old
    return RandomPropagation(values, unit or "")
