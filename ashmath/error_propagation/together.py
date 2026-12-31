"""Several measurements: their covariance, and their weighted mean."""

from ..core.functions import sqrt
from ..core.matrix import Matrix, inverse
from ..core.num import Num
from ..statistics.distributions import chi_square_cdf
from ..physics.unit_table import read
from .measurement import Measurement, _of, _Source, _uncertainty

__all__ = ["correlated_measurements", "measurement_covariance", "measurement_correlation", "weighted_mean", "WeightedMean"]


def _root_of(rows):
    """L with L L^T = the matrix, which may have the determinant 0 but no negative eigenvalues."""
    n = len(rows)
    L = [[Num(0)] * n for _ in range(n)]
    tiny = Num(10) ** (-Num.precision // 2)
    for j in range(n):
        left = rows[j][j] - sum((c * c for c in L[j][:j]), Num(0))
        if left < -tiny * abs(rows[j][j]):
            raise ValueError("no numbers can be correlated like this")
        whole = left > tiny * abs(rows[j][j])
        L[j][j] = sqrt(left) if whole else Num(0)
        for i in range(j + 1, n):
            rest = rows[i][j] - sum((a * b for a, b in zip(L[i][:j], L[j][:j])), Num(0))
            if whole:
                L[i][j] = rest / L[j][j]
            elif rest ** 2 > tiny * abs(rows[i][i] * rows[j][j]):
                raise ValueError("no numbers can be correlated like this")
    return L


def _rows(M, n, what):
    rows = M.entries if isinstance(M, Matrix) else M
    rows = [[Num(c) for c in row] for row in rows]
    if len(rows) != n or any(len(row) != n for row in rows):
        raise ValueError(f"{what} needs {n} rows with {n} numbers")
    if any(abs(rows[i][j] - rows[j][i]) > Num(10) ** -12 * (abs(rows[i][j]) + abs(rows[j][i])) for i in range(n) for j in range(i)):
        raise ValueError(f"{what} must be the same above and below its diagonal")
    return rows


def _with_covariance(values, covariance, units=None, names=None, freedom=None):
    """Measurements with this covariance. freedom is how many spare points it was estimated from."""
    n = len(values)
    L, pool = _root_of(covariance), object()
    names = names or [None] * n
    sources = [_Source(name, freedom=freedom, pool=pool) for name in names]
    return tuple(_of(v, dict(u), {s: c for s, c in zip(sources, row)}, name)
                 for v, u, row, name in zip(values, units or [{}] * n, L, names))


def correlated_measurements(values, uncertainties=None, correlations=None, covariance=None, units=None, names=None):
    """Several measurements whose errors belong together.

    Parameters
    ----------
    values : list of number
        The values.
    uncertainties : list of number, optional
        Their standard uncertainties.
    correlations : Matrix or list, optional
        The correlation of every pair, with 1 on the diagonal. For two values it can be a single number.
    covariance : Matrix or list, optional
        The covariance matrix, in place of the other two.
    units : str or list of str, optional
        One unit for all, or one for each.
    names : list of str, optional
        What they are.

    Returns
    -------
    tuple of Measurement
        One for each value.

    Raises
    ------
    ValueError
        If the lists don't have the same length, or no numbers can be correlated like that.

    See Also
    --------
    measurement_covariance : The other way round.

    Examples
    --------
    >>> a, b = correlated_measurements([1, 2], [0.1, 0.1], 0.8)
    >>> a + b, a - b
    (Measurement('3.00 +- 0.19'), Measurement('-1.000 +- 0.063'))
    """
    values = [Num(v) for v in values]
    n = len(values)
    if not n:
        raise ValueError("there are no values")
    unit_list = [units] * n if units is None or isinstance(units, str) else list(units)
    names = list(names) if names is not None else None
    if len(unit_list) != n or names is not None and len(names) != n:
        raise ValueError(f"there must be {n} units and names, one for each value")
    unit_list = [read(u or "") for u in unit_list]
    if covariance is not None:
        if uncertainties is not None or correlations is not None:
            raise ValueError("give the covariance, or the uncertainties and correlations")
        return _with_covariance(values, _rows(covariance, n, "the covariance"), unit_list, names)
    if uncertainties is None or correlations is None:
        raise ValueError("this needs uncertainties and correlations, or a covariance")
    offs = [_uncertainty(u, v, d) for u, v, d in zip(uncertainties, values, unit_list)]
    if len(offs) != n:
        raise ValueError(f"there must be {n} uncertainties")
    if not isinstance(correlations, (list, tuple, Matrix)):
        if n != 2:
            raise ValueError("a single correlation is only for two values")
        correlations = [[1, correlations], [correlations, 1]]
    rows = _rows(correlations, n, "the table of correlations")
    if any(rows[i][i] != 1 for i in range(n)):
        raise ValueError("everything has the correlation 1 with itself")
    return _with_covariance(values, [[c * offs[i] * offs[j] for j, c in enumerate(row)] for i, row in enumerate(rows)], unit_list, names)


def _shared(a, b):
    return sum((p * b._parts[s] for s, p in a._parts.items() if s in b._parts), Num(0))


def measurement_covariance(*measurements):
    """The covariance matrix of some measurements.

    Parameters
    ----------
    *measurements : Measurement
        The measurements.

    Returns
    -------
    Matrix
        The squared uncertainties on the diagonal, and the covariance of each pair elsewhere. Plain numbers, for the units that the measurements have.

    See Also
    --------
    measurement_correlation : Numbers from -1 to 1.
    covariance : Of two lists of numbers.

    Examples
    --------
    >>> x, y = Measurement("1.0 +- 0.1"), Measurement("2.0 +- 0.2")
    >>> measurement_covariance(x, x + y)
    Matrix([[0.01, 0.01],
            [0.01, 0.05]])
    """
    found = [m if isinstance(m, Measurement) else Measurement(m) for m in measurements]
    if not found:
        raise ValueError("measurement_covariance needs some measurements")
    return Matrix([[_shared(a, b) for b in found] for a in found])


def measurement_correlation(a, b):
    """How much the errors of two measurements belong together.

    Parameters
    ----------
    a, b : Measurement
        The two.

    Returns
    -------
    Num
        From -1 to 1. 0 if they are independent.

    Raises
    ------
    ValueError
        If one of them has no uncertainty.

    See Also
    --------
    measurement_covariance : For several at once.

    Examples
    --------
    >>> x, y = Measurement("3.0 +- 0.3"), Measurement("4.0 +- 0.4")
    >>> measurement_correlation(x, x + y)
    0.6
    >>> measurement_correlation(x, y)
    0
    """
    a, b = (m if isinstance(m, Measurement) else Measurement(m) for m in (a, b))
    if not a._parts or not b._parts:
        raise ValueError("an exact number has no correlation")
    return _shared(a, b) / (a.uncertainty * b.uncertainty)


class WeightedMean:
    """The mean of several measurements of the same thing. This is what weighted_mean returns.

    See Also
    --------
    weighted_mean : How to get one.

    Notes
    -----
    .mean is the mean, a Measurement, and .weights says how much each one counts. .chi_square is the sum of their squared distances from the mean in
    standard uncertainties, .df their number minus 1 and .p_value how likely such a sum is by chance. If that is tiny, the measurements
    don't agree. .scale is sqrt(chi_square/df), and .scaled is the mean with an uncertainty that is larger by this factor if it's above 1.

    Examples
    --------
    >>> w = weighted_mean(["10.1 +- 0.1", "10.4 +- 0.1"])
    >>> w.mean, w.scaled
    (Measurement('10.250 +- 0.071'), Measurement('10.25 +- 0.15'))
    >>> w.chi_square, w.df, round(w.p_value, 4)
    (4.5, 1, 0.0339)
    """

    def __init__(self, mean, weights, chi_square, df):
        self.mean, self.weights, self.chi_square, self.df = mean, weights, chi_square, df

    @property
    def p_value(self):
        """How likely it is that they differ this much just by chance."""
        return chi_square_cdf(self.chi_square, self.df, upper=True)

    @property
    def scale(self):
        """How much larger the uncertainties would have to be to fit the differences."""
        return sqrt(self.chi_square / self.df)

    @property
    def scaled(self):
        """The mean, with a larger uncertainty if the measurements differ more than they should."""
        k = self.scale
        m = self.mean
        return m if k <= 1 else _of(m._value, m._units, {s: p * k for s, p in m._parts.items()})

    def __repr__(self):
        return f"<weighted mean {self.mean}, chi_square {self.chi_square:.4g} for {self.df} df>"


def weighted_mean(measurements):
    """The best mean of several measurements of the same thing.

    Parameters
    ----------
    measurements : list of Measurement or str
        At least 2. They can have different units, and can be correlated.

    Returns
    -------
    WeightedMean
        It has .mean, a Measurement, and .p_value, which says if they agree.

    Raises
    ------
    ValueError
        If there are fewer than 2, or one has no uncertainty.

    See Also
    --------
    mean : Of plain numbers that all count the same.
    Measurement.from_readings : For repeated readings.

    Notes
    -----
    Each one counts with 1/uncertainty**2, so the exact ones count most. For correlated ones it takes the weights that make the
    uncertainty of the mean smallest. One of the weights can then be negative.

    Examples
    --------
    >>> w = weighted_mean(["9.79 +- 0.02 m/s^2", "9.82 +- 0.01 m/s^2", "981.5 +- 1.5 cm/s^2"])
    >>> w
    <weighted mean 9.8143 +- 0.0077 m/s^2, chi_square 1.803 for 2 df>
    >>> [round(k, 3) for k in w.weights]
    [0.148, 0.59, 0.262]
    """
    given = [m if isinstance(m, Measurement) else Measurement(m) for m in measurements]
    if len(given) < 2:
        raise ValueError("weighted_mean needs at least 2 measurements")
    given = [m.to(given[0].unit) for m in given]
    if not all(m._parts for m in given):
        raise ValueError("a measurement without an uncertainty can't be weighed. Give each one an uncertainty")
    n = len(given)
    if len({s for m in given for s in m._parts}) == sum(len(m._parts) for m in given):         # independent
        raw = [1 / m.uncertainty ** 2 for m in given]

        def times_inverse(v):
            return [a * b for a, b in zip(raw, v)]
    else:
        C = measurement_covariance(*given)
        try:
            upside_down = inverse(C).entries
        except (ZeroDivisionError, ValueError, ArithmeticError):
            raise ValueError("these follow from each other, so there is no single best mean") from None

        def times_inverse(v):
            return [sum((a * b for a, b in zip(row, v)), Num(0)) for row in upside_down]
        raw = times_inverse([Num(1)] * n)
    total = sum(raw, Num(0))
    weights = [w / total for w in raw]
    parts = {}
    for w, m in zip(weights, given):
        for s, p in m._parts.items():
            parts[s] = parts.get(s, Num(0)) + w * p
    mean = _of(sum((w * m._value for w, m in zip(weights, given)), Num(0)), given[0]._units, parts)
    gaps = [m._value - mean._value for m in given]
    chi_square = sum((a * b for a, b in zip(gaps, times_inverse(gaps))), Num(0))
    return WeightedMean(mean, weights, chi_square, n - 1)
