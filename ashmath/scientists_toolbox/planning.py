"""How many measurements an experiment needs."""

from ..core.float_functions import erfc, exp, lgamma, log, sqrt
from ..core import functions
from ..core.num import Num
from ..core.precision import _log10_size
from ..special.gamma_family import loggamma
from ..special.error_functions import erfc as erfc_of
from ..statistics.distributions import t_quantile

__all__ = ["sample_size", "power_of_test"]


def _above(x):
    """The chance of a normal number to be above x."""
    return erfc(x / sqrt(2)) / 2


def _power(shift, df, level, sides):
    """The chance that |T| is beyond its limit, where T = (Z + shift)/s and s**2 is chi-square/df, as a float with about 8 digits."""
    limit = float(t_quantile(Num(1) - Num(level) / sides, df))
    # The density of s, on both sides of 1, where nearly everything is within 9 standard deviations.
    whole = log(2) + df / 2 * log(df / 2) - lgamma(df / 2)
    low, high, n = max(0.0, 1 - 9 / sqrt(2 * df)), 1 + 12 / sqrt(2 * df), 2000
    step, total = (high - low) / n, 0.0
    for k in range(1, n):
        s = low + k * step
        density = exp(whole + (df - 1) * log(s) - df * s * s / 2)
        beyond = _above(limit * s - shift) + (_above(limit * s + shift) if sides == 2 else 0)
        total += (4 if k % 2 else 2) * density * beyond
    return min(total * step / 3, 1.0)


def _exact_power(shift, df, level, sides):
    """The same with all digits of Num.precision."""
    old = Num.precision
    try:
        Num.precision = old + 12 + max(_log10_size(df), 0)
        ln, e, wide = functions.ln, functions.exp, functions.sqrt(Num(2))
        limit = t_quantile(1 - level / sides, df)
        half = Num(df) / 2
        whole = ln(Num(2)) + half * ln(half) - loggamma(half)
        smallest = ln(level) - (old + 8) * ln(Num(10))

        def part(u):
            """The density of u = ln(s) times the chance to be beyond, or None where the density is as good as 0."""
            s = e(u)
            density = whole + df * u - half * s * s
            if density < smallest:
                return None
            beyond = erfc_of((limit * s - shift) / wide)
            if sides == 2:
                beyond += erfc_of((limit * s + shift) / wide)
            return e(density) * beyond / 2

        def beside(start, step):
            """The sum over start, start + step, ..., until nothing comes any more."""
            total, u = Num(0), start
            while True:
                v = part(u)
                if v is None:
                    return total
                total, u = total + v, u + step

        # a plain sum over evenly spaced u: half the step gives at least twice as many right digits
        h = 1 / functions.sqrt(Num(df)) / 2
        total = beside(Num(0), h) + beside(-h, -h)
        found = total * h
        for _ in range(20):
            total += beside(h / 2, h) + beside(-h / 2, -h)
            h /= 2
            last, found = found, total * h
            if abs(found - last) <= Num(10) ** -(old * 11 // 20 + 4) * found:
                break
        else:
            raise ArithmeticError("the power can't be worked out for these numbers")
    finally:
        Num.precision = old
    return min(found + 0, Num(1))


def _given(difference, deviation, level, groups, sides):
    from ..physics.quantities import Quantity
    Num.precision += 15
    try:
        ratio = Quantity(difference) / Quantity(deviation)
    finally:
        Num.precision -= 15
    if isinstance(ratio, Quantity):
        raise ValueError("the difference and the deviation must have the same kind of unit")
    size, level = abs(Num(ratio)), Num(level)
    if not size:
        raise ValueError("no number of measurements shows a difference of 0")
    if not 0 < level < 1:
        raise ValueError("the level must be between 0 and 1")
    if groups not in (1, 2) or sides not in (1, 2):
        raise ValueError("groups and sides must be 1 or 2")
    if float(Quantity(deviation).value) <= 0:
        raise ValueError("the deviation must be above 0")
    return size, level


def _chance(n, size, level, groups, sides):
    return _power(float(size) * sqrt(n / groups), groups * (n - 1), float(level), sides)


def _exact_chance(n, size, level, groups, sides):
    Num.precision += 15
    try:
        shift = size * functions.sqrt(Num(n) / groups)
    finally:
        Num.precision -= 15
    return _exact_power(shift, groups * (n - 1), level, sides)


def power_of_test(count, difference, deviation, level=0.05, groups=2, sides=2):
    """How likely an experiment is to show a difference that is really there.

    Parameters
    ----------
    count : int
        How many measurements in each group.
    difference : number or Quantity
        The true difference between the two means, or between the mean and a fixed value if there is one group.
    deviation : number or Quantity
        The standard deviation of a single measurement.
    level : number
        The p-value below which you believe it.
    groups : int
        2 to compare two groups, or 1 for one group or for differences of pairs.
    sides : int
        2 if the difference can go both ways, or 1 if you only look for one direction.

    Returns
    -------
    Num
        The chance that t_test gives a p-value below the level.

    Raises
    ------
    ValueError
        If count is below 2, or the other numbers make no sense.

    See Also
    --------
    sample_size : How many you need.
    t_test : The test itself.

    Examples
    --------
    >>> round(power_of_test(20, 5, 6), 4)
    0.7285
    """
    size, level = _given(difference, deviation, level, groups, sides)
    if isinstance(count, bool) or not isinstance(count, int) or count < 2:
        raise ValueError("count must be a whole number, 2 or more")
    return _exact_chance(count, size, level, groups, sides)


def sample_size(difference, deviation, power=0.8, level=0.05, groups=2, sides=2):
    """How many measurements it takes to show a difference.

    Parameters
    ----------
    difference : number or Quantity
        The smallest difference that you want to find.
    deviation : number or Quantity
        The standard deviation of a single measurement.
    power : number
        How likely you want to find it.
    level : number
        The p-value below which you believe it.
    groups : int
        2 to compare two groups, or 1 for one group or for differences of pairs.
    sides : int
        2 if the difference can go both ways, or 1 if you only look for one direction.

    Returns
    -------
    int
        How many in each group.

    Raises
    ------
    ValueError
        If the numbers make no sense.

    See Also
    --------
    power_of_test : The chance for a given number.

    Examples
    --------
    >>> sample_size(difference=5, deviation=10)
    64
    >>> sample_size("2 mm", "0.3 cm", power=0.9, groups=1)
    26
    """
    size, level = _given(difference, deviation, level, groups, sides)
    power = Num(power)
    if not level < power < 1:
        raise ValueError("the power must be between the level and 1")

    def enough(n):
        """Is the power reached with n? Floats decide it, unless it is close."""
        found = _chance(n, size, level, groups, sides)
        if abs(found - float(power)) < 1e-6:
            found = _exact_chance(n, size, level, groups, sides)
        return found >= power
    high = 2
    while not enough(high):
        high *= 2
        if high > 10 ** 9:
            raise ValueError("this would need more than a billion measurements")
    low = high // 2
    while high - low > 1:
        middle = (low + high) // 2
        if middle >= 2 and enough(middle):
            high = middle
        else:
            low = middle
    return max(high, 2)
