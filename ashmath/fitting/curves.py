"""Curves that go as close as they can to given points."""

from ..core.num import Num
from ..core.compiled import _compiled
from ..core.expressions import _arity
from ..core.functions import sqrt
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number
from ..core.vector import Vector, _is_function
from ..calculus.optimization import _newton_step, _slope, _value
from ..statistics.regression import _least_squares, _r_squared, _short

__all__ = ["polyfit", "curve_fit", "CurveFit"]


def _data(xs, ys, what):
    xs, ys = [Num(x) for x in xs], [Num(y) for y in ys]
    if len(xs) != len(ys):
        raise ValueError(f"{what} needs an x for every y ({len(xs)} and {len(ys)})")
    if not all(v.is_real() for v in xs + ys):
        raise ValueError(f"{what} needs real numbers")
    return xs, ys


def polyfit(xs, ys, degree):
    """The polynomial of a given degree that fits points best (least squares).

    Parameters
    ----------
    xs, ys : list of number
        The points.
    degree : int
        The highest power it can have.

    Returns
    -------
    Polynomial
        The one with the smallest sum of squared errors in y. Its coefficients are exact
        fractions.

    Raises
    ------
    ValueError
        If the lists differ in length, degree is negative, or there are fewer than degree + 1
        different x.

    See Also
    --------
    linear_regression : For a line, and tells you how good the fit is.
    interpolate : Goes through all the points.
    curve_fit : Curves that aren't polynomials.

    Examples
    --------
    >>> polyfit([0, 1, 2, 3], [1, 2, 4, 9], 2)
    (10*x**2 - 4*x + 11)/10
    """
    xs, ys = _data(xs, ys, "polyfit")
    degree = _whole_number(degree, "degree")
    if degree < 0:
        raise ValueError("degree must be 0 or more")
    different = len(set(xs))
    if different <= degree:
        raise ValueError(f"degree {degree} needs points at {degree + 1} or more different x, "
                         f"not {different}")
    old = Num.precision
    Num.precision = max([old] + [len(str(x._re[0])) * (degree + 1) for x in xs])
    try:                                       # so that the powers are exact
        columns = [[x ** k for x in xs] for k in range(degree + 1)]
    finally:
        Num.precision = old
    return Polynomial(_least_squares(columns, ys)[0])


# ---------------------------------------------------------------------------
# Any curve
#
# To find the parameters p with the smallest sum of (f(x, p) - y)**2, treat f as a
# straight line in p, using its slopes, and go to where that line fits best. If
# that isn't better, take a shorter step that goes more steeply downhill (this is
# the Levenberg-Marquardt method). Once close, Newton's method, which also uses
# second derivatives, gets all the digits: each step doubles how many are right.
#
# Parameters can have very different sizes. So steps are measured by how much they
# change the curve: `scale` is the length of each column of slopes.
# ---------------------------------------------------------------------------

_LOW = 40                    # digits used while getting close


class _Curve:
    def __init__(self, f, n, xs, ys, weights=None):
        """weights are 1/uncertainty for each y. Without them all count the same."""
        self.n, self.xs, self.ys, self.weights = n, xs, ys, weights
        self.f = _compiled(f, n + 1)
        self.first = [_slope(f, j + 1) for j in range(n)]
        self.second = [[_compiled(_slope(self.first[j], k + 1), n + 1) for k in range(j + 1)]
                       for j in range(n)]
        self.first = [_compiled(s, n + 1) for s in self.first]
        heights = ys if weights is None else [y * w for y, w in zip(ys, weights)]
        self.height = sqrt(sum((y * y for y in heights), Num(0))) or Num(1)

    def gaps(self, p):
        """f - y at each point, times its weight, or None if f has no real value at one."""
        out = []
        for x, y in zip(self.xs, self.ys):
            value = _value(self.f, x, *p)
            if value is None:
                return None
            out.append(value - y)
        return out if self.weights is None else [r * w for r, w in zip(out, self.weights)]

    def equations(self, p, gaps, bends):
        """(H, g, scale) for the next step, where H d = -g and d is in units of scale."""
        n, slopes = self.n, []
        for s in self.first:
            column = [_value(s, x, *p) for x in self.xs]
            if None in column:
                raise ArithmeticError("couldn't fit the curve: it has no slope at "
                                      f"{_shown(p)}")
            slopes.append(column if self.weights is None else [s * w for s, w in zip(column, self.weights)])
        scale = [sqrt(sum((s * s for s in column), Num(0))) or Num(1) for column in slopes]
        g = [sum((s * r for s, r in zip(column, gaps)), Num(0)) / size
             for column, size in zip(slopes, scale)]
        H = []
        for j in range(n):
            row = []
            for k in range(j + 1):
                total = sum((a * b for a, b in zip(slopes[j], slopes[k])), Num(0))
                if bends:
                    total += sum((r * w * Num(self.second[j][k](x, *p)).real
                                  for x, r, w in zip(self.xs, gaps, self.weights or [1] * len(gaps)) if r), Num(0))
                row.append(total / (scale[j] * scale[k]))
            H.append(row)
        return H, g, scale

    def get_close(self, p):
        gaps = self.gaps(p)
        if gaps is None:
            raise ValueError(f"f has no real value at every x for the start {_shown(p)}")
        cost, damping = _squares(gaps), Num("0.001")
        for _ in range(1000):
            H, g, scale = self.equations(p, gaps, False)
            while True:
                step, _ = _newton_step(H, g, damping, Num(0))
                if step is None:
                    damping *= 10
                    continue
                size = max(abs(c) for c in step)
                new = [a + c / s for a, c, s in zip(p, step, scale)]
                new_gaps = self.gaps(new)
                if new_gaps is not None and _squares(new_gaps) < cost:
                    break
                if size <= self.height * Num(10) ** -15:
                    return p                   # nowhere better to go
                damping *= 10
            p, gaps, cost = new, new_gaps, _squares(new_gaps)
            damping = max(damping / 10, Num(10) ** -12)
            if size <= self.height * Num(10) ** -8 and damping < 1:
                return p
        raise ArithmeticError("couldn't fit the curve: it didn't settle anywhere from this start")

    def finish(self, p, digits):
        """All the digits, by Newton's method."""
        previous = None
        for _ in range(60):
            gaps = self.gaps(p)
            if gaps is None:
                break
            H, g, scale = self.equations(p, gaps, True)
            step, _ = _newton_step(H, g, Num(0), Num(10) ** -(digits + 8))
            if step is None:
                break
            size = max(abs(c) for c in step)
            if previous is not None and size > previous and size > self.height * Num("1e-6"):
                break
            previous = size
            p = [a + c / s for a, c, s in zip(p, step, scale)]
            if size <= self.height * Num(10) ** -(digits + 5):
                return [a if abs(a) * s > self.height * Num(10) ** -(digits + 3) else Num(0)
                        for a, s in zip(p, scale)]
        raise ArithmeticError("couldn't fit the curve: no single choice of parameters is best "
                              f"near {_shown(p)}. Two of them may do the same thing, or another "
                              "start may help")

    def inverse(self, p, gaps, digits):
        """The inverse of (slopes^T slopes), a list of columns."""
        H, _, scale = self.equations(p, gaps, False)
        out = []
        for j in range(self.n):
            unit = [Num(-1 if i == j else 0) for i in range(self.n)]
            column, _ = _newton_step(H, unit, Num(0), Num(10) ** -(digits + 8))
            if column is None:
                raise ArithmeticError("couldn't fit the curve: many choices of parameters are "
                                      "equally good. Two of them may do the same thing")
            out.append([c / (scale[j] * s) for c, s in zip(column, scale)])
        return out

    def spreads(self, p, gaps, digits):
        """The diagonal of that inverse."""
        return [column[j] for j, column in enumerate(self.inverse(p, gaps, digits))]


def _squares(gaps):
    return sum((r * r for r in gaps), Num(0))


def _shown(p):
    return "[" + ", ".join(_short(a) for a in p) + "]"


class CurveFit:
    """A curve fitted to points. This is what curve_fit returns.

    See Also
    --------
    curve_fit : How to get one.
    LinearRegression : The same for lines.

    Notes
    -----
    ``fit(x)`` gives the curve's value. .parameters is a Vector with the best parameters, and .df is
    the number of points minus the number of parameters.

    Examples
    --------
    >>> fit = curve_fit(lambda x, a: a * x**2, [1, 2, 3], [2, 8, 17], 1, precision=10)
    >>> fit.parameters
    Vector(1.908163265)
    >>> fit.residuals
    [0.091836734693877551020408163265306122449, 0.367346938775510204081632653061224489796, -0.17346938775510204081632653061224489796]
    >>> fit.df
    2
    """

    def __init__(self, f, parameters, spreads, gaps, ys):
        self._f, self._spreads, self._gaps, self._ys = f, spreads, gaps, ys
        self.parameters = Vector(parameters)
        self.df = len(ys) - len(parameters)

    def __call__(self, x):
        return self._f(x, *self.parameters)

    @property
    def residuals(self):
        """For every point, y minus what the curve gives there."""
        return [-r + 0 for r in self._gaps]

    @property
    def r_squared(self):
        """The part of the variance of y that the curve explains."""
        return _r_squared(_Q.of(_squares(self._gaps)), self._ys)

    @property
    def standard_errors(self):
        """How far off each parameter may be, as a Vector. It needs more points than parameters."""
        if not self.df:
            raise ValueError("there are no points to spare to work out the errors from")
        return Vector([sqrt(v * _squares(self._gaps) / self.df) for v in self._spreads])

    def __repr__(self):
        return f"<curve fit: parameters = {_shown(self.parameters)}>"


def curve_fit(f, xs, ys, start, precision=None):
    """Find the parameters that make a curve fit points best (least squares).

    Parameters
    ----------
    f : function
        The curve. It takes x first and then the parameters, and must be smooth in them.
    xs, ys : list of number
        The points.
    start : list of number, or number
        A guess for each parameter.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    CurveFit
        The fit. It has .parameters, .r_squared and more, and you can call it to get the curve.

    Raises
    ------
    ValueError
        If there are fewer points than parameters, or start doesn't fit f or gives no real
        values.
    TypeError
        If f isn't a function.
    ArithmeticError
        If it finds no best choice from this start.

    See Also
    --------
    linear_regression, polyfit : Easier, and they need no guess.
    fit_report : Takes the errors of the points into account, and gives the parameters with their uncertainties.
    minimize : Finds the lowest point of any function.

    Notes
    -----
    It goes downhill from start, to the smallest sum of squared errors in y. A poor guess can end in
    a fit that isn't the best of all.

    Examples
    --------
    >>> fit = curve_fit(lambda x, a, b: a * exp(b * x), [0, 1, 2, 3], [2, 3, 5, 7], [1, 1])
    >>> fit.parameters
    Vector(2.080068841941368549722850878730654795352900408389, 0.40948329270447361769165940969596147082282984606956)
    >>> fit(4)
    10.700967533490875107907612517532347455904476639691
    >>> fit.r_squared
    0.99222478667613749794735828089010400197084516736789
    """
    if not _is_function(f):
        raise TypeError("f must be a function, like lambda x, a, b: a*x + b")
    xs, ys = _data(xs, ys, "curve_fit")
    start = [Num(a) for a in start] if isinstance(start, (list, tuple, Vector)) else [Num(start)]
    n = len(start)
    if not n or not all(a.is_real() for a in start):
        raise ValueError("start needs a real number for each parameter")
    if _arity(f) not in (0, n + 1):            # 0: lambda *x
        raise ValueError(f"f has {_arity(f)} variables, so after x it takes {_arity(f) - 1} "
                         f"parameters, but start has {n} numbers")
    if len(xs) < n:
        raise ValueError(f"{n} parameters need at least {n} points, not {len(xs)}")
    old = Num.precision
    digits = old if precision is None else precision
    if not isinstance(digits, int) or isinstance(digits, bool) or digits < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    try:
        Num.precision = _LOW
        curve = _Curve(f, n, xs, ys)
        close = curve.get_close(start)
        Num.precision = max(digits + 25, _LOW)
        best = curve.finish(close, digits)
        gaps = curve.gaps(best)
        spreads = curve.spreads(best, gaps, digits)
        tiny = curve.height * Num(10) ** -(digits + 3)
        gaps = [r if abs(r) > tiny else Num(0) for r in gaps]
        Num.precision = digits
        best = [a + 0 for a in best]
    finally:
        Num.precision = old
    return CurveFit(f, best, spreads, gaps, ys)
