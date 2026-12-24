"""Linear regression: the straight line, or plane, that fits data best."""

from ..core.num import Num
from ..core.functions import sqrt
from ..core.polynomial import _Q
from ..core.precision import _special
from ..core.vector import Vector
from .descriptive import _whole_data
from .distributions import t_cdf

__all__ = ["linear_regression", "LinearRegression"]


# ---------------------------------------------------------------------------
# Exact least squares
#
# The best b in y = X b solves (X^T X) b = X^T y. With rounded numbers that loses
# digits when columns are nearly alike. But every Num is a whole number times a
# power of 10, so here it is all done with whole numbers, and b comes out as exact
# fractions. Rows are cleared by Bareiss's method, where every division comes out
# whole.
# ---------------------------------------------------------------------------

def _least_squares(columns, ys):
    """(b, the diagonal of 1/(X^T X), the sum of squares left over), exactly.
    None if the columns depend on each other."""
    whole, places = zip(*[_whole_data(c, "the fit") for c in columns])
    y, place = _whole_data(ys, "the fit")
    k = len(whole)
    M = [[sum(a * b for a, b in zip(u, v)) for v in whole] + [sum(a * b for a, b in zip(u, y))]
         + [int(i == j) for j in range(k)] for i, u in enumerate(whole)]
    products, before = [row[k] for row in M], 1
    for i in range(k):
        pivot = M[i][i]
        if not pivot:
            return None
        for j in range(k):
            if j != i:
                f = M[j][i]
                M[j] = [(pivot * a - f * b) // before for a, b in zip(M[j], M[i])]
        before = pivot
    b = [_Q(M[i][k], before) for i in range(k)]
    left = _Q(sum(a * a for a in y) * before - sum(p * M[i][k] for i, p in enumerate(products)),
              before)

    def ten(e):
        return _Q(10 ** e) if e >= 0 else _Q(1, 10 ** -e)
    return ([c * ten(place - e) for c, e in zip(b, places)],
            [_Q(M[i][k + 1 + i], before) * ten(-2 * e) for i, e in enumerate(places)],
            left * ten(2 * place))


def _spread(ys):
    """The sum of (y - mean)**2, exactly."""
    whole, e = _whole_data(ys, "the fit")
    return _Q(len(whole) * sum(y * y for y in whole) - sum(whole) ** 2, len(whole)) * _Q.of(
        Num(10) ** (2 * e))


def _r_squared(left, ys):
    spread = _spread(ys)
    if not spread:
        raise ValueError("r_squared has no meaning when all the y are the same")
    return (1 - left / spread).num()


def _short(x):
    return f"{Num(x):.6g}"


class LinearRegression:
    """A line fitted to points. This is what linear_regression returns.

    See Also
    --------
    linear_regression : How to get one.
    CurveFit : The same for other curves.

    Notes
    -----
    ``fit(x)`` gives the y that the fit predicts, or ``fit(x1, x2, ...)`` with several variables.
    .df is the degrees of freedom: the number of points minus the number of coefficients.

    Examples
    --------
    >>> fit = linear_regression([1, 2, 3, 4], [2, 4, 5, 9])
    >>> fit.slope, fit.intercept
    (Num('2.2'), Num('-0.5'))
    >>> fit.residuals
    [Num('0.3'), Num('0.1'), Num('-1.1'), Num('0.7')]
    >>> fit.df
    2
    >>> fit.p_values
    [Num('0.70888874513020901276608726456894724641377880541556'), Num('0.035236178762267863807958516828130825397226275378421')]
    """

    def __init__(self, exact, inverse, left, rows, ys):
        self._exact, self._inverse, self._left = exact, inverse, left
        self._rows, self._ys = rows, ys
        self.df = len(ys) - len(exact)

    @property
    def coefficients(self):
        """A list with the intercept first and then every slope."""
        return [c.num() for c in self._exact]

    @property
    def intercept(self):
        """The y where all x are 0."""
        return self._exact[0].num()

    @property
    def slope(self):
        """How much y goes up when x goes up by 1. A ValueError if there are several variables."""
        if len(self._exact) != 2:
            raise ValueError("there are several slopes: use coefficients[1:]")
        return self._exact[1].num()

    def __call__(self, *x):
        if len(x) == 1 and isinstance(x[0], (list, tuple, Vector)):
            x = tuple(x[0])
        if len(x) != len(self._exact) - 1:
            raise ValueError(f"this fit takes {len(self._exact) - 1} numbers, not {len(x)}")
        return sum((c * v for c, v in zip(self.coefficients[1:], x)), self.intercept)

    @property
    def residuals(self):
        """For every point, y minus what the line gives there."""
        out = []
        for row, y in zip(self._rows, self._ys):
            fitted = self._exact[0]
            for c, x in zip(self._exact[1:], row):
                fitted = fitted + c * _Q.of(x)
            out.append((_Q.of(y) - fitted).num())
        return out

    @property
    def r_squared(self):
        """The part of the variance of y that the line explains, from 0 to 1."""
        return _r_squared(self._left, self._ys)

    @property
    def standard_errors(self):
        """For every coefficient, about how far off it may be. It needs more points than coefficients."""
        if not self.df:
            raise ValueError("there are no points to spare to work out the errors from")
        return [sqrt((v * self._left / self.df).num()) for v in self._inverse]

    @property
    def p_values(self):
        """For every coefficient, how likely such a value is by chance if it is really 0 (a t-test)."""
        out = []
        for c, error in zip(self.coefficients, self.standard_errors):
            if error:
                out.append(_two_sided(c, error, self.df))
            else:                              # every point is exactly on the line
                out.append(Num(0 if c else 1))
        return out

    def __repr__(self):
        several = len(self._exact) > 2
        text = _short(self.intercept)
        for i, c in enumerate(self.coefficients[1:], 1):
            text += f" {'-' if c < 0 else '+'} {_short(abs(c))}*x{i if several else ''}"
        return f"<linear regression: y = {text}>"


@_special
def _two_sided(value, error, df):
    return 2 * t_cdf(abs(value / error), df, upper=True)


def linear_regression(xs, ys):
    """The straight line that fits points best (least squares).

    Parameters
    ----------
    xs : list
        The x of each point. For several variables, a list of numbers for each point.
    ys : list of number
        The y of each point.

    Returns
    -------
    LinearRegression
        The fit. It has .slope, .intercept, .r_squared and more, and you can call it to predict
        y.

    Raises
    ------
    ValueError
        If there are too few points, the lists differ in length, or no single line is best
        because all x are the same.

    See Also
    --------
    polyfit : A polynomial instead of a line.
    curve_fit : Any other curve.
    correlation : How close the points are to a line.

    Notes
    -----
    The best line has the smallest sum of squared errors in y.

    Examples
    --------
    >>> fit = linear_regression([1, 2, 3, 4], [2, 4, 5, 9])
    >>> fit
    <linear regression: y = -0.5 + 2.2*x>
    >>> fit(5)
    Num('10.5')
    >>> fit.r_squared
    Num('0.93076923076923076923076923076923076923076923076923')

    With two variables:

    >>> linear_regression([[1, 5], [2, 3], [3, 8], [4, 1]], [1, 2, 3, 5])
    <linear regression: y = 0.0432099 + 1.23663*x1 - 0.090535*x2>
    """
    rows = [list(x) if isinstance(x, (list, tuple, Vector)) else [x] for x in xs]
    rows, ys = [[Num(x) for x in row] for row in rows], [Num(y) for y in ys]
    if len(rows) != len(ys):
        raise ValueError(f"linear_regression needs an x for every y ({len(rows)} and {len(ys)})")
    if not rows or not rows[0]:
        raise ValueError("linear_regression needs some points")
    if len({len(row) for row in rows}) != 1:
        raise ValueError("every point needs the same number of variables")
    if len(rows) <= len(rows[0]):
        raise ValueError(f"linear_regression needs at least {len(rows[0]) + 1} points here")
    found = _least_squares([[1] * len(rows)] + [list(c) for c in zip(*rows)], ys)
    if found is None:
        raise ValueError("no single line fits best: a variable is always the same, "
                         "or follows from the others")
    return LinearRegression(*found, rows, ys)
