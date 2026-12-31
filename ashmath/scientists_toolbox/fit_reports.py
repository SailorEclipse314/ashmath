"""Curves fitted to points with uncertainties, and everything to say about how good the fit is."""

from ..core.compiled import _compiled
from ..core.expressions import Expr, _arity, _var_names
from ..core.functions import ln, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector, _is_function
from ..calculus.optimization import _slope, _value
from ..data_tables.columns import Column
from ..data_tables.tables import Table
from ..error_propagation.measurement import Measurement, _of
from ..error_propagation.propagating import propagate_errors
from ..error_propagation.together import _with_covariance
from ..fitting.curves import _Curve, _LOW, _shown, _squares
from ..physics.quantities import Quantity
from ..physics.unit_table import read
from ..statistics.distributions import chi_square_cdf, normal_quantile, t_cdf, t_quantile

__all__ = ["fit_report", "FitReport", "compare_fits"]


def _read(x):
    """"0.1" and "2 mm" as numbers."""
    return Quantity(x) if isinstance(x, str) else x


def _data(values, errors, what):
    """(numbers, uncertainties or None, unit, name) of a list of numbers, Measurements or Quantities, or a Column."""
    column = values if isinstance(values, Column) else Column([Measurement(v) if isinstance(v, str) else v for v in values])
    if column.kind not in ("number", "measurement"):
        raise ValueError(f"{what} must be numbers, without missing ones")
    numbers, gaps = column.numbers, None
    if None in numbers:
        raise ValueError(f"{what} has a missing value. Leave that point out, for example with drop_missing()")
    if not all(v.is_real() for v in numbers):
        raise ValueError("fit_report needs real numbers")
    if errors is not None:
        if column.kind == "measurement" and any(column.uncertainties):
            raise ValueError(f"{what} has uncertainties already")
        if isinstance(errors, (Column, list, tuple, Vector)):
            given = errors if isinstance(errors, Column) else Column([_read(e) for e in errors])
        else:
            given = Column([_read(errors)] * len(numbers))
        if given.unit and given.unit != column.unit:
            given = given.to(column.unit)
        gaps = given.numbers
        if len(gaps) != len(numbers):
            raise ValueError(f"there must be an uncertainty for each value of {what}")
        if any(g is None or g < 0 for g in gaps):
            raise ValueError("an uncertainty must be a number that is 0 or more")
    elif column.kind == "measurement":
        gaps = column.uncertainties
    if gaps is not None and not any(gaps):
        gaps = None
    return numbers, gaps, column.unit, column.name


class FitReport:
    """A curve fitted to points, with everything about its errors. This is what fit_report returns.

    See Also
    --------
    fit_report : How to get one.
    compare_fits : Which of several curves is best.

    Notes
    -----
    .parameters is a tuple with a Measurement for each parameter. They know how they are correlated, so you can calculate with them. ``fit["a"]`` is the one that is
    called a, and .values is a Vector with only the numbers. ``fit(x)`` gives the curve's value, and .predict(x) also its uncertainty.

    .chi_square is the sum of the squared residuals, each divided by the uncertainty of its point. .df is the number of points minus the number of parameters, and
    .count the number of points. If the points had no uncertainties, these are plain squares, and .sigma says how far the points are from the curve.

    Printing it shows the whole report.

    Examples
    --------
    >>> fit = fit_report(lambda x, a, b: a + b*x, [1, 2, 3, 4], [2.1, 3.9, 6.2, 7.8], y_errors=0.2)
    >>> print(fit)
    a = 0.15 +- 0.24
    b = 1.940 +- 0.089
    chi_square = 2.05 for 2 degrees of freedom, p = 0.3588
    R^2 = 0.995661
    correlations: a, b: -0.9129
    >>> fit["a"], fit(5), fit.predict(5)
    (Measurement('0.15 +- 0.24'), 9.85, Measurement('9.85 +- 0.24'))
    """

    def __init__(self, f, names, values, covariance, xs, ys, weights, x_errors, y_errors, known, labels, units):
        self._f, self.names, self.values = f, names, Vector(values)
        self._covariance, self._xs, self._ys, self._weights = covariance, xs, ys, weights
        self._x_errors, self._y_errors, self._known, self._labels = x_errors, y_errors, known, labels
        self.count, self.df = len(ys), len(ys) - len(values)
        gaps = [Num(f(x, *values)) - y for x, y in zip(xs, ys)]
        height = max(abs(y) for y in ys)
        self._gaps = [r if abs(r) > height * Num(10) ** (3 - Num.precision) else Num(0) for r in gaps]
        self.chi_square = _squares([r * w for r, w in zip(self._gaps, weights)] if weights else self._gaps)
        self._slopes = [_slope(f, k + 1) for k in range(len(values))]
        self.parameters = _with_covariance(list(values), covariance, [read(u or "") for u in units], names, None if known else self.df)

    def __call__(self, x):
        return self._f(Num(x), *self.values)

    def __getitem__(self, name):
        if name not in self.names:
            raise KeyError(f"there is no parameter {name!r}, only {', '.join(self.names)}")
        return self.parameters[self.names.index(name)]

    # ---- how good it is ----

    @property
    def covariance(self):
        """The covariance matrix of the parameters."""
        return Matrix(self._covariance)

    @property
    def correlations(self):
        """The correlation of every two parameters, a Matrix. Close to 1 or -1 means that the points can hardly tell them apart."""
        C = self._covariance
        off = [sqrt(C[k][k]) for k in range(len(C))]
        return Matrix([[Num(1) if i == j else c / (off[i] * off[j]) if off[i] and off[j] else Num(0) for j, c in enumerate(row)] for i, row in enumerate(C)])

    @property
    def reduced_chi_square(self):
        """chi_square/df. Near 1 the curve and the uncertainties of the points fit together."""
        if not self.df:
            raise ValueError("there are no points to spare to judge the fit by")
        return self.chi_square / self.df

    @property
    def sigma(self):
        """How far the points typically are from the curve, sqrt(reduced_chi_square)."""
        return sqrt(self.reduced_chi_square)

    @property
    def p_value(self):
        """How likely points would be at least this far from the curve by chance, if it is the right one. It needs the uncertainties of the points."""
        if not self._known:
            raise ValueError("this needs the uncertainties of the points. Without them the scatter is used to find how large they are")
        if not self.df:
            raise ValueError("there are no points to spare to judge the fit by")
        return chi_square_cdf(self.chi_square, self.df, upper=True)

    @property
    def r_squared(self):
        """The part of the (weighted) variance of y that the curve explains."""
        w = [v * v for v in self._weights] if self._weights else [Num(1)] * self.count
        middle = sum((a * y for a, y in zip(w, self._ys)), Num(0)) / sum(w, Num(0))
        whole = sum((a * (y - middle) ** 2 for a, y in zip(w, self._ys)), Num(0))
        if not whole:
            raise ValueError("r_squared has no meaning when all the y are the same")
        return 1 - self.chi_square / whole

    @property
    def _misfit(self):
        """(-2 ln of the likelihood without what is the same for every curve, the number of things that were fitted)"""
        k = len(self.names)
        if self._known:
            return self.chi_square, k
        if not self.chi_square:
            raise ValueError("this curve goes exactly through all the points, so there is no scatter to compare with")
        return self.count * ln(self.chi_square / self.count), k + 1

    @property
    def aic(self):
        """Akaike's criterion, corrected for few points. The curve with the smallest one predicts new points best."""
        misfit, k = self._misfit
        if self.count - k - 1 <= 0:
            raise ValueError(f"with {k} fitted numbers this needs at least {k + 2} points")
        return misfit + 2 * k + Num(2 * k * (k + 1)) / (self.count - k - 1)

    @property
    def bic(self):
        """The Bayesian criterion. The curve with the smallest one is the most likely, and it likes few parameters more than aic does."""
        misfit, k = self._misfit
        return misfit + k * ln(self.count)

    @property
    def residuals(self):
        """For every point, y minus what the curve gives there."""
        return [-r + 0 for r in self._gaps]

    @property
    def standardized_residuals(self):
        """The residuals divided by the uncertainty of each point, or by sigma if there are none. More than 3 is unusual."""
        if self._weights:
            return [r * w for r, w in zip(self.residuals, self._weights)]
        return [r / self.sigma if self.chi_square else Num(0) for r in self.residuals]

    # ---- the parameters ----

    @property
    def p_values(self):
        """For each parameter, how likely such a value is by chance if it is really 0."""
        out = []
        for m in self.parameters:
            off = m.uncertainty
            if not off:
                out.append(Num(0 if m.value else 1))
            elif self._known:
                out.append(chi_square_cdf((m.value / off) ** 2, 1, upper=True))
            else:
                out.append(2 * t_cdf(abs(m.value / off), self.df, upper=True))
        return out

    def interval(self, name, level="0.95"):
        """The two ends that a parameter is between with this chance, from how much worse the fit gets.

        Parameters
        ----------
        name : str
            The parameter.
        level : number
            The chance, between 0 and 1.

        Returns
        -------
        tuple of Num or Quantity
            The two ends. For curves that bend a lot when the parameter changes, one can be further away than the other. An end is inf or -inf if the points don't limit it.

        Notes
        -----
        It moves the parameter away from its best value and fits the others again, until chi_square has gone up by the square of the usual number of standard
        errors. This is the profile likelihood. ``fit["a"].interval()`` is quicker and takes the same distance to both sides.

        Examples
        --------
        >>> fit = fit_report(lambda t, a, k: a*exp(-k*t), [0, 1, 2, 3], [10, 5, 3, 1], y_errors=1)
        >>> [round(end, 3) for end in fit["k"].interval()], [round(end, 3) for end in fit.interval("k")]
        ([0.404, 0.934], [0.44, 0.993])
        """
        from ..calculus.series import inf
        m, j, n = self[name], self.names.index(name), len(self.names)
        level = Num(level)
        if not 0 < level < 1:
            raise ValueError("the level must be between 0 and 1")
        if not self._known and not self.df:
            raise ValueError("there are no points to spare to work out the errors from")
        rest = (1 - level) / 2
        far = normal_quantile(rest, upper=True) if self._known else t_quantile(rest, self.df, upper=True)
        allowed = far ** 2 * (1 if self._known else self.reduced_chi_square)
        if not m.uncertainty:
            return (m.quantity, m.quantity)
        old = Num.precision
        ends = []
        try:
            Num.precision = 30
            f, others = self._f, [v for k, v in enumerate(self.values) if k != j]

            def excess(value, start):
                """How much more chi_square is than allowed with this value, and the best others."""
                def g(x, *q):
                    return f(x, *q[:j], value, *q[j:])
                g._names = ["x"] + [f"p{k}" for k in range(n - 1)]
                curve = _Curve(g, n - 1, self._xs, self._ys, self._weights)
                best = curve.get_close(start) if n > 1 else []
                gaps = curve.gaps(best)
                return None if gaps is None else _squares(gaps) - self.chi_square - allowed, best
            for sign in (-1, 1):
                a, at_a, start, step = m.value, -allowed, others, far * m.uncertainty
                found = None
                for _ in range(40):                          # go out until it is too bad
                    b = a + sign * step
                    try:
                        at_b, best = excess(b, start)
                    except (ArithmeticError, ValueError):
                        at_b = None
                    if at_b is None:                         # there is no such curve: go less far
                        step /= 4
                        if step < m.uncertainty / 10 ** 6:
                            found = a
                            break
                        continue
                    if at_b >= 0:
                        break
                    a, at_a, start, step = b, at_b, best, step * Num("1.6")
                else:
                    ends.append(sign * inf)
                    continue
                if found is None:
                    for _ in range(60):                      # the regula falsi of Illinois
                        c = b - at_b * (b - a) / (at_b - at_a)
                        at_c, best = excess(c, start)
                        if abs(at_c) < allowed * Num(10) ** -14:
                            break
                        if (at_c < 0) == (at_b < 0):
                            at_a /= 2
                        else:
                            a, at_a = b, at_b
                        b, at_b, start = c, at_c, best
                    found = c
                ends.append(found)
        finally:
            Num.precision = old
        ends = [e if e in (inf, -inf) else Num(f"{e:.12g}") for e in ends]
        return tuple(Quantity(e, m.unit) if m.unit else e for e in ends)

    # ---- the curve ----

    def predict(self, x):
        """The value of the curve with the uncertainty that comes from the parameters.

        Parameters
        ----------
        x : number or Measurement
            Where.

        Returns
        -------
        Measurement
            It is correlated with the parameters. A new point would also have its own error.
        """
        at = x if isinstance(x, Measurement) else Num(x)
        found = propagate_errors(self._f, at, *[_of(m._value, {}, m._parts) for m in self.parameters])
        return _of(found._value, read(self._labels[1][1] or ""), found._parts)

    def band(self, level="0.95", points=False):
        """The two curves that the true one is between with this chance.

        Parameters
        ----------
        level : number
            The chance, at any one x.
        points : bool
            With True it's where a new point would be, which is further away. That needs points that all have the same uncertainty.

        Returns
        -------
        tuple of function
            The lower and the upper one.

        Examples
        --------
        >>> fit = fit_report(1, [0, 1, 2, 3], [0, 1, 2, 4])
        >>> low, high = fit.band()
        >>> round(low(1), 3), round(high(1), 3)
        (0.187, 2.013)
        """
        level = Num(level)
        if not 0 < level < 1:
            raise ValueError("the level must be between 0 and 1")
        rest = (1 - level) / 2
        if not self._known and not self.df:
            raise ValueError("there are no points to spare to work out the errors from")
        far = normal_quantile(rest, upper=True) if self._known else t_quantile(rest, self.df, upper=True)
        extra = Num(0)
        if points:
            if self._weights and len(set(self._weights)) > 1:
                raise ValueError("the points have different uncertainties, so it isn't clear what a new one would have")
            extra = 1 / self._weights[0] ** 2 if self._weights else self.reduced_chi_square
        f, slopes, values, C, n = self._f, self._slopes, list(self.values), self._covariance, len(self.values)

        def width(x):
            if isinstance(x, Expr):
                raise TypeError("the band has no single formula")        # the slopes need numbers, so a plot works them out one by one
            g = [s(x, *values) for s in slopes]
            total = extra + sum((g[i] * g[i] * C[i][i] for i in range(n)), Num(0)) + 2 * sum((g[i] * g[k] * C[i][k] for i in range(n) for k in range(i)), Num(0))
            return far * sqrt(total)
        return (lambda x: f(x, *values) - width(x)), (lambda x: f(x, *values) + width(x))

    def plot(self, level="0.95", **style):
        """A plot of the points, the curve and its band.

        Parameters
        ----------
        level : number or None
            How sure the band is. None leaves it out.
        **style
            Styles for the points, as in Plot.points.

        Returns
        -------
        Plot
            Show it with .show().

        Raises
        ------
        RuntimeError
            Without the C++ core, which plots need.
        """
        from ..plotting.plot import Plot
        p = Plot()
        low, high = min(self._xs), max(self._xs)
        room = (high - low) / 20 or Num(1)
        values = list(self.values)
        if level is not None and (self._known or self.df):
            lower, upper = self.band(level)
            p.area(upper, x=(float(low - room), float(high + room)), to=lower, label=f"{float(level) * 100:g}% band", color="#e0a030")
        f = self._f
        p.function(lambda x: f(x, *values), x=(float(low - room), float(high + room)), label="fit", color="#d04040")
        errors = {}
        if self._x_errors:
            errors["x_error"] = [float(e) for e in self._x_errors]
        if self._y_errors:
            errors["error"] = [float(e) for e in self._y_errors]
        p.points([float(x) for x in self._xs], [float(y) for y in self._ys], **{"label": "data", "color": "#3060c0", **errors, **style})
        names = [f"{name} [{unit}]" if unit else name for name, unit in self._labels]
        p.settings(x_label=names[0], y_label=names[1])
        return p

    # ---- output ----

    def table(self):
        """The parameters as a Table.

        Returns
        -------
        Table
            With the name, value, uncertainty, 95% interval and p-value of each. They are in the units of the parameters.

        Examples
        --------
        >>> fit_report(1, [0, 1, 2, 3], [0, 1, 2, 4]).table()
        parameter  value  uncertainty       low     high    p-value
        c0          -0.2     0.324037  -1.59422  1.19422        0.6
        c1           1.3     0.173205  0.554759  2.04524  0.0172924
        """
        rows = []
        for m, p in zip(self.parameters, self.p_values):
            low, high = (m.interval() if m.uncertainty else (m.quantity, m.quantity))
            rows.append({"parameter": m._name, "value": m.value, "uncertainty": m.uncertainty, "low": getattr(low, "value", low), "high": getattr(high, "value", high), "p-value": p})
        if any(m.unit for m in self.parameters):
            rows = [{**row, "unit": m.unit} for row, m in zip(rows, self.parameters)]
        return Table(rows)

    def __str__(self):
        lines = [f"{name} = {m}" for name, m in zip(self.names, self.parameters)]
        if self.df:
            free = f"{self.df} degree{'s' * (self.df > 1)} of freedom"
            lines.append(f"chi_square = {self.chi_square:.4g} for {free}, p = {self.p_value:.4g}" if self._known else f"scatter of the points = {self.sigma:.4g}, {free}")
        try:
            lines.append(f"R^2 = {self.r_squared:.6g}")
        except ValueError:
            pass
        n = len(self.names)
        if 1 < n <= 6:
            C = self.correlations
            pairs = [f"{self.names[i]}, {self.names[k]}: {C[i, k]:.4g}" for i in range(n) for k in range(i + 1, n)]
            lines.append("correlations: " + "; ".join(pairs))
        return "\n".join(lines)

    def __repr__(self):
        return "<fit: " + ", ".join(f"{name} = {m}" for name, m in zip(self.names, self.parameters)) + ">"


def _best(f, n, xs, ys, weights, start, digits):
    """(the best parameters, the inverse of slopes^T slopes)."""
    old = Num.precision
    try:
        Num.precision = _LOW
        curve = _Curve(f, n, xs, ys, weights)
        close = curve.get_close(start)
        Num.precision = max(digits + 25, _LOW)
        best = curve.finish(close, digits)
        inverse = curve.inverse(best, curve.gaps(best), digits)
        Num.precision = digits
        return [a + 0 for a in best], [[c + 0 for c in column] for column in inverse]
    finally:
        Num.precision = old


def fit_report(f, xs, ys, start=None, y_errors=None, x_errors=None, names=None, units=None, scale=False, precision=None):
    """Fit a curve to points, and say how sure everything about it is.

    Parameters
    ----------
    f : function or int
        The curve. It takes x first and then the parameters, and must be smooth in them. A whole number means a polynomial of this degree, c0 + c1*x + c2*x**2 + ...
    xs, ys : list or Column
        The points. They can be Measurements, and then their uncertainties count.
    start : list of number, optional
        A guess for each parameter, 1 if you leave it out. For a curve like a*exp(b*x) a good guess matters.
    y_errors, x_errors : number, list or Column, optional
        The standard uncertainties of the points: one for all, or one for each.
    names : list of str, optional
        What to call the parameters. Usually the names in f.
    units : list of str, optional
        The units of the parameters, for the report. The fit itself uses the numbers in the units of the columns.
    scale : bool
        With True only the ratios of the uncertainties count, and their size is taken from the scatter of the points.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    FitReport
        The parameters with their uncertainties and correlations, chi_square, p-value and more. Print it to see the report.

    Raises
    ------
    ValueError
        If there are fewer points than parameters, some points have no uncertainty although others do, or start gives no real values.
    ArithmeticError
        If it finds no best choice from this start.

    See Also
    --------
    curve_fit, linear_regression : Shorter answers for points without uncertainties.
    compare_fits : Which of several curves is best.
    propagate_errors : The uncertainty of something that you work out from the parameters.

    Notes
    -----
    A point counts with 1/uncertainty**2. If there are no uncertainties, all points count the same, and the parameters get theirs from how much the points scatter.

    An error in x is turned into one in y with the slope of the curve there, and the fit is repeated until nothing changes. That is right if the curve is
    nearly straight over the size of the error.

    The uncertainties treat the curve as a straight function of the parameters. FitReport.interval doesn't.

    Examples
    --------
    How long half of a radioactive sample takes to decay:

    >>> hours, counts = [0, 1, 2, 3, 4, 5], [1003, 705, 487, 361, 242, 180]
    >>> fit = fit_report(lambda t, N, k: N*exp(-k*t), hours, counts, start=[1000, 0.5], y_errors=[sqrt(n) for n in counts])
    >>> print(fit)
    N = 998 +- 26
    k = 0.348 +- 0.012
    chi_square = 0.7934 for 4 degrees of freedom, p = 0.9393
    R^2 = 0.999068
    correlations: N, k: 0.7121
    >>> ln(2)/fit["k"]
    Measurement('1.993 +- 0.069')
    """
    if isinstance(f, int) and not isinstance(f, bool):
        if f < 0:
            raise ValueError("the degree must be 0 or more")
        degree = f

        def f(x, *c):
            total = c[-1]
            for a in c[-2::-1]:
                total = total * x + a
            return total
        f._names = ["x"] + [f"c{k}" for k in range(degree + 1)]
    if not _is_function(f):
        raise TypeError("f must be a function, like lambda x, a, b: a*x + b, or the degree of a polynomial")
    count = _arity(f) - 1
    if start is not None:
        start = [Num(a) for a in start] if isinstance(start, (list, tuple, Vector)) else [Num(start)]
        if count >= 0 and count != len(start):
            raise ValueError(f"f takes {count} parameters after x, but start has {len(start)} numbers")
    elif count < 1:
        raise ValueError("f needs parameters after x" if count == 0 else "give start, because f doesn't say how many parameters it has")
    else:
        start = [Num(1)] * count
    n = len(start)
    if not n or not all(a.is_real() for a in start):
        raise ValueError("start needs a real number for each parameter")
    if names is None:
        names = list(getattr(f, "_names", None) or getattr(getattr(f, "__code__", None), "co_varnames", _var_names(f)))[1:n + 1]
        if len(names) != n:
            names = [f"p{k + 1}" for k in range(n)]
    names = list(names)
    units = [None] * n if units is None else list(units)
    if len(names) != n or len(units) != n or len(set(names)) != n:
        raise ValueError(f"there must be {n} different names, and as many units")
    xs, dx, x_unit, x_name = _data(xs, x_errors, "x")
    ys, dy, y_unit, y_name = _data(ys, y_errors, "y")
    if len(xs) != len(ys):
        raise ValueError(f"fit_report needs an x for every y ({len(xs)} and {len(ys)})")
    if len(xs) < n:
        raise ValueError(f"{n} parameters need at least {n} points, not {len(xs)}")
    digits = Num.precision if precision is None else precision
    if not isinstance(digits, int) or isinstance(digits, bool) or digits < 1:
        raise ValueError("precision must be a whole number, 1 or more")

    def weights_for(squares):
        if not all(squares):
            raise ValueError("some points have no uncertainty, so they would count infinitely much. Give each one an uncertainty")
        return [1 / sqrt(s) for s in squares]
    weights = None
    if dx is None:
        if dy is not None:
            weights = weights_for([e * e for e in dy])
        best, inverse = _best(f, n, xs, ys, weights, start, digits)
    else:
        slope, squares = _compiled(_slope(f, 0), n + 1), [e * e for e in dy] if dy is not None else [Num(0)] * len(xs)
        best = _best(f, n, xs, ys, None if not all(squares) else weights_for(squares), start, 20)[0]
        rough = 20
        for _ in range(200):
            slopes = [_value(slope, x, *best) for x in xs]
            if None in slopes:
                raise ArithmeticError(f"couldn't fit the curve: it has no slope at {_shown(best)}")
            weights = weights_for([s + (e * d) ** 2 for s, e, d in zip(squares, dx, slopes)])
            before = best
            best, inverse = _best(f, n, xs, ys, weights, best, rough)
            off = max(abs(a - b) / (sqrt(column[k]) or 1) for k, (a, b, column) in enumerate(zip(best, before, inverse)))
            if off < Num(10) ** -min(digits, 12):
                if rough == digits:
                    break
                rough = digits
        else:
            raise ArithmeticError("couldn't fit the curve: with the errors in x it didn't settle anywhere")
    known = weights is not None and not scale
    if not known:
        df = len(ys) - n
        if df:
            gaps = [Num(f(x, *best)) - y for x, y in zip(xs, ys)]
            each = _squares([r * w for r, w in zip(gaps, weights)] if weights else gaps) / df
            if each < Num(10) ** (6 - 2 * digits) * max(y * y for y in ys):          # exactly on the curve
                each = Num(0)
            inverse = [[c * each for c in column] for column in inverse]
        else:
            raise ValueError("there are no points to spare to work out the errors from. Add a point, or give y_errors")
    labels = [(x_name or "x", x_unit), (y_name or "y", y_unit)]
    return FitReport(f, names, best, inverse, xs, ys, weights, dx, dy, known, labels, units)


def compare_fits(fits):
    """Compare several curves that were fitted to the same points.

    Parameters
    ----------
    fits : dict or list of FitReport
        The fits, with a name for each if it's a dict.

    Returns
    -------
    Table
        A row for each fit, the best first: the number of parameters, .chi_square, .aic and .bic, and the weight, which is about how likely it is that this is the best one of them.

    Raises
    ------
    ValueError
        If they weren't fitted to the same points with the same uncertainties.

    See Also
    --------
    fit_report : Makes the fits.

    Notes
    -----
    A curve with more parameters always gets closer to the points. aic and bic add something for each parameter to make up for that. A difference in aic of less than 2 means little, and more than 10 decides it.
    With errors in x the comparison is only rough, because the weights of the points depend on the curve.

    Examples
    --------
    >>> xs, ys = [0, 1, 2, 3, 4, 5, 6, 7], [1.1, 1.9, 3.2, 3.9, 5.1, 6.1, 6.8, 8.1]
    >>> compare_fits({"line": fit_report(1, xs, ys), "parabola": fit_report(2, xs, ys), "constant": fit_report(0, xs, ys)})
    fit       parameters  chi_square       aic       bic      weight
    line               2    0.132857  -20.7834  -26.5451    0.990618
    parabola           3    0.132619  -11.4644    -24.48  0.00938241
    constant           1      41.535   19.5768   17.3356  1.70535e-9
    """
    named = list(fits.items()) if isinstance(fits, dict) else [(f"fit {k + 1}", fit) for k, fit in enumerate(fits)]
    if not named or not all(isinstance(fit, FitReport) for _, fit in named):
        raise TypeError("compare_fits needs FitReports, from fit_report")
    first = named[0][1]
    for _, fit in named:
        if fit._xs != first._xs or fit._ys != first._ys or fit._known != first._known or fit._x_errors != first._x_errors or fit._y_errors != first._y_errors:
            raise ValueError("these fits don't have the same points and uncertainties, so they can't be compared")
    named.sort(key=lambda item: item[1].aic)
    low = named[0][1].aic
    raw = [((low - fit.aic) / 2).exp() for _, fit in named]
    total = sum(raw, Num(0))
    return Table([{"fit": str(name), "parameters": len(fit.names), "chi_square": fit.chi_square, "aic": fit.aic, "bic": fit.bic, "weight": r / total} for (name, fit), r in zip(named, raw)])
