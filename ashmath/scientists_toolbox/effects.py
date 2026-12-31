"""What the results of an experiment say: the effect of each factor, and the best conditions."""

from itertools import combinations

from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from ..data_tables.columns import Column
from ..data_tables.tables import Table
from ..linear_algebra.eigen import eigenvalues
from ..physics.quantities import Quantity, _make
from ..statistics.descriptive import median
from ..statistics.distributions import t_cdf
from ..statistics.regression import linear_regression

__all__ = ["factor_effects", "response_surface", "ResponseSurface"]


def _response(table, response):
    if not isinstance(table, Table):
        raise TypeError("this needs a Table with the design and the results")
    c = table._column(response)
    if c.kind not in ("number", "measurement") or c.count < len(c):
        raise ValueError(f"the column {response!r} needs a number for each run")
    return c


def _coded(column, name):
    """The values as -1 for the lowest and 1 for the highest, and (middle, half the width)."""
    values = column.numbers
    if None in values:
        raise ValueError(f"the factor {name!r} has a missing value")
    if any(not isinstance(v, Num) for v in values):
        levels = list(dict.fromkeys(values))
        if len(levels) != 2:
            raise ValueError(f"the factor {name!r} must have two values, or be made of numbers")
        return [Num(-1 if v == levels[0] else 1) for v in values], None
    low, high = min(values), max(values)
    if low == high:
        raise ValueError(f"the factor {name!r} is always the same")
    middle, half = (low + high) / 2, (high - low) / 2
    return [(v - middle) / half for v in values], (middle, half)


def factor_effects(table, response, factors=None, order=2):
    """How much each factor changes the result, and each pair of factors together.

    Parameters
    ----------
    table : Table
        A design with two values for each factor, and a column with the results.
    response : str
        The column with the results.
    factors : list of str, optional
        The factors. Without it all other columns.
    order : int
        1 for single factors only, 2 for pairs too, and so on.

    Returns
    -------
    Table
        A row for each effect, the largest first: how much the result goes up on average from the low to the high value, its uncertainty, and the p-value: how likely
        such an effect is by chance. "same as" has the effects that this design can't tell apart from it.

    Raises
    ------
    ValueError
        If a result is missing, or a factor is always the same.

    See Also
    --------
    factorial_design, fractional_design, plackett_burman_design : The designs for this.
    response_surface : For numbers with more than two values.
    anova : Compares groups.

    Notes
    -----
    A pair like T*p has an effect if T does more at a high p than at a low one. The uncertainty comes from runs that are left over. If there are none, it comes from the smallest
    effects, by the method of Lenth, because most effects are usually only noise.

    Examples
    --------
    >>> t = factorial_design({"T [degC]": (20, 80), "p [bar]": (1, 5)}, copies=2)
    >>> t = t.with_column("yield", [50, 70, 54, 90, 52, 71, 55, 88], "%")
    >>> factor_effects(t, "yield")
    effect  size [%]  uncertainty [%]      p-value  same as
    T             27         0.790569   4.38509e-6
    p             11         0.790569  0.000154715
    T*p          7.5         0.790569  0.000688909
    """
    result = _response(table, response)
    if factors is None:
        factors = [name for name in table.columns if name != response]
    if not factors:
        raise ValueError("there are no factors")
    codes = {name: _coded(table._column(name), name)[0] for name in factors}
    columns, same = {}, {}
    n = len(table)
    for size in range(1, order + 1):
        for group in combinations(factors, size):
            word = [Num(1)] * n
            for name in group:
                word = [a * b for a, b in zip(word, codes[name])]
            text = "*".join(group)
            for other, column in columns.items():
                if word == column or word == [-v for v in column]:
                    same[other].append(("" if word == column else "-") + text)
                    break
            else:
                if len(set(word)) > 1:
                    columns[text], same[text] = word, []
    ys = result.numbers
    if n < len(columns) + 1:
        raise ValueError(f"{len(columns)} effects need at least {len(columns) + 1} runs, not {n}. Take a lower order or fewer factors")
    if n > len(columns) + 1:
        fit = linear_regression([list(row) for row in zip(*columns.values())], ys)
        sizes = [2 * c for c in fit.coefficients[1:]]
        errors, chances = [2 * e for e in fit.standard_errors[1:]], fit.p_values[1:]
    else:
        square = Matrix([[Num(1)] + [c[i] for c in columns.values()] for i in range(n)])
        try:
            sizes = [2 * c for c in list(solve(square, Vector(ys)))[1:]]
        except (ZeroDivisionError, ValueError, ArithmeticError):
            raise ValueError("this design can't tell the effects apart. Take a lower order") from None
        off, freedom = _lenth(sizes), Num(len(sizes)) / 3
        errors = [off] * len(sizes)
        chances = [None if off is None else (2 * t_cdf(abs(s / off), freedom, upper=True) if off else Num(0 if s else 1)) for s in sizes]
    order_of = sorted(range(len(sizes)), key=lambda k: -abs(sizes[k]))
    names = list(columns)
    unit = "K" if result.unit in ("degC", "degF") else result.unit
    if result.unit == "degF":
        sizes, errors = [s * 5 / 9 for s in sizes], [None if e is None else e * 5 / 9 for e in errors]
    return Table({"effect": [names[k] for k in order_of], "size": Column([sizes[k] for k in order_of], unit or None), "uncertainty": Column([errors[k] for k in order_of], unit or None),
                  "p-value": [chances[k] for k in order_of], "same as": [", ".join(same[names[k]]) for k in order_of]})


def _lenth(sizes):
    """The standard error from the many effects that are small, or None if there are too few."""
    if len(sizes) < 3:
        return None
    sizes = [abs(s) for s in sizes]
    rough = Num("1.5") * median(sizes)
    small = [s for s in sizes if s < Num("2.5") * rough]
    return Num("1.5") * median(small) if small else Num(0)


class ResponseSurface:
    """A curved surface through the results of an experiment. This is what response_surface returns.

    See Also
    --------
    response_surface : How to get one.

    Notes
    -----
    .best is a dict with the value of each factor where the surface is level, .value the result there, and .kind says if that is a "maximum", a "minimum", or a "saddle", from
    which it goes up in some directions and down in others. .inside is True if it lies between the values that were tried. If not, don't trust it, and do new experiments in that direction.

    ``surface(T=60, p=3)`` gives the result that it predicts. .fit is the LinearRegression behind it, for factors that go from -1 to 1.

    Examples
    --------
    >>> t = central_composite_design({"x": (0, 10), "y": (0, 2)}, distance="face", center=2)
    >>> t = t.with_column("z", lambda x, y: 100 - (x - 6)**2 - 5*(y - 1)**2 + x*y/10)
    >>> s = response_surface(t, "z")
    >>> s.kind, s.inside, round(s.best["x"], 3), round(s.best["y"], 3)
    ('maximum', True, 6.053, 1.061)
    >>> round(s(x=6, y=1), 3), round(s.r_squared, 6)
    (100.6, 1)
    """

    def __init__(self, names, scales, units, unit, fit):
        self.names, self._scales, self._units, self._unit, self.fit = names, scales, units, unit, fit
        k, c = len(names), fit.coefficients
        self._linear = c[1:k + 1]
        B = [[Num(0)] * k for _ in range(k)]
        at = k + 1
        for i in range(k):
            B[i][i] = c[at]
            at += 1
        for i, j in combinations(range(k), 2):
            B[i][j] = B[j][i] = c[at] / 2
            at += 1
        self._bends = B
        try:
            place = [v / -2 for v in solve(Matrix(B), Vector(self._linear))]
        except (ZeroDivisionError, ValueError, ArithmeticError):
            place = None
        self._place = place
        if place is None:
            self.kind = "flat"
        else:
            signs = {v > 0 for v in (Num(e).real for e in eigenvalues(Matrix(B)))}
            self.kind = "saddle" if len(signs) > 1 else "minimum" if True in signs else "maximum"

    def _with_unit(self, value, units):
        return _make(value, units) if units else value

    @property
    def best(self):
        """Where the surface is level, a dict, or None if it is nowhere."""
        if self._place is None:
            return None
        return {name: self._with_unit(middle + half * v, units) for name, (middle, half), units, v in zip(self.names, self._scales, self._units, self._place)}

    @property
    def inside(self):
        """Is that place between the values that were tried?"""
        return self._place is not None and all(abs(v) <= 1 for v in self._place)

    @property
    def value(self):
        """The result at that place."""
        return None if self._place is None else self._with_unit(self._at(self._place), self._unit)

    @property
    def r_squared(self):
        """The part of the variance of the results that the surface explains."""
        return self.fit.r_squared

    def _at(self, x):
        k = len(x)
        return self.fit(*x, *[v * v for v in x], *[x[i] * x[j] for i, j in combinations(range(k), 2)])

    def __call__(self, **factors):
        if set(factors) != set(self.names):
            raise ValueError(f"this needs a value for each of {', '.join(self.names)}")
        x = []
        for name, (middle, half), units in zip(self.names, self._scales, self._units):
            v = factors[name]
            if units and isinstance(v, (str, Quantity)):
                v = Column([Quantity(v)], _make(Num(1), units).unit)._values[0]
            x.append((Num(v) - middle) / half)
        return self._with_unit(self._at(x), self._unit)

    def __repr__(self):
        if self._place is None:
            return "<response surface that is level nowhere>"
        where = ", ".join(f"{name} = {v:.4g}" for name, v in self.best.items())
        return f"<response surface with a {self.kind} of {self.value:.4g} at {where}{'' if self.inside else ', outside of what was tried'}>"


def response_surface(table, response, factors=None):
    """The conditions with the best result, from a curved surface through the results.

    Parameters
    ----------
    table : Table
        A design such as from central_composite_design, and a column with the results.
    response : str
        The column with the results.
    factors : list of str, optional
        The factors. Without it all other columns.

    Returns
    -------
    ResponseSurface
        With .best, .kind and .value. Call it to predict other results.

    Raises
    ------
    ValueError
        If there are too few runs, or fewer than three different values of a factor.

    See Also
    --------
    central_composite_design, box_behnken_design : The designs for this.
    factor_effects : For factors with two values.

    Notes
    -----
    The surface has a term for each factor, its square, and each pair.

    Examples
    --------
    >>> t = box_behnken_design({"T [degC]": (40, 80), "t [min]": (10, 30), "pH": (5, 9)})
    >>> results = [62, 70, 65, 74, 60, 69, 58, 66, 63, 66, 60, 64, 77, 78, 76]
    >>> response_surface(t.with_column("yield", results, "%"), "yield")
    <response surface with a maximum of 78.21 % at T = 69.34 degC, t = 22 min, pH = 6.856>
    """
    result = _response(table, response)
    if factors is None:
        factors = [name for name in table.columns if name != response]
    if not factors:
        raise ValueError("there are no factors")
    codes, scales = [], []
    for name in factors:
        code, scale = _coded(table._column(name), name)
        if scale is None:
            raise ValueError(f"the factor {name!r} isn't made of numbers")
        if len(set(code)) < 3:
            raise ValueError(f"the factor {name!r} has only two values, so nothing shows how the result bends")
        codes.append(code)
        scales.append(scale)
    columns = codes + [[v * v for v in c] for c in codes] + [[a * b for a, b in zip(codes[i], codes[j])] for i, j in combinations(range(len(codes)), 2)]
    if len(table) <= len(columns):
        raise ValueError(f"this surface has {len(columns) + 1} parameters, so it needs at least {len(columns) + 1} runs, not {len(table)}")
    fit = linear_regression([list(row) for row in zip(*columns)], result.numbers)
    return ResponseSurface(list(factors), scales, [table._column(name)._units for name in factors], result._units, fit)
