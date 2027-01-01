"""From data to an equation: the letters of a stochastic differential equation that make a path most likely."""

from ..calculus.float_code import _float_function, _NoCode, _solved, _TROUBLE
from ..core.float_functions import exp as _exp, expm1, isfinite, log as _log, pi as _pi, sqrt as _root
from ..core.num import Num
from ..core.expressions import _simplify
from ..stochastic_calculus.ito_formulas import _slope
from ..stochastic_calculus.ito_processes import ItoProcess
from ..statistics.distributions import normal_cdf

__all__ = ["SDEFit", "fit_sde"]


class SDEFit:
    """A stochastic differential equation that was fitted to data, as fit_sde gives it.

    See Also
    --------
    fit_sde : How to get one.

    Notes
    -----
    ``fit.values`` and ``fit.errors`` are dicts with the letters and their standard errors, and ``fit.process`` is the ItoProcess with these numbers.
    ``fit.log_likelihood`` and ``fit.aic`` compare equations for the same data: the lower the AIC, the better. ``fit.residuals`` has how far off each step was from what
    was expected, in standard deviations. If the equation is right, they look like normal random numbers with mean 0 and sd 1.

    Examples
    --------
    >>> data = ItoProcess.brownian("0.5", 2).simulate(100, 0, steps=400, seed=1)
    >>> fit = fit_sde(ItoProcess.brownian(), data, {"mu": 0, "sigma": 1})
    >>> [(name, round(v, 3), round(fit.errors[name], 3)) for name, v in fit.values.items()]
    [('mu', 0.787, 0.189), ('sigma', 1.889, 0.067)]
    """

    def __init__(self, process, values, errors, height, residuals):
        self.values, self.errors, self.log_likelihood, self.residuals = values, errors, height, residuals
        self.process = process.put(**values)
        self.aic = 2 * len(values) - 2 * height

    def chance(self):
        """How likely residuals are that are at least as far from normal as these (Kolmogorov and Smirnov). If it is small, such as below 0.01, the equation doesn't describe the
        data. It is a little too large, since the letters were fitted."""
        r = sorted(self.residuals)
        n = len(r)
        far = max(max((k + 1) / n - p, p - k / n) for k, p in enumerate(float(normal_cdf(Num(repr(v)))) for v in r))
        x = (_root(n) + 0.12 + 0.11 / _root(n)) * far
        if x < 0.2:
            return 1.0
        return min(1.0, max(0.0, 2 * sum((-1) ** (k - 1) * _exp(-2 * k * k * x * x) for k in range(1, 101))))

    def __repr__(self):
        from ..error_propagation.measurement import Measurement
        parts = []
        for name, v in self.values.items():
            e = self.errors[name]
            parts.append(f"{name} = {Measurement(v, e)}" if e else f"{name} = {v}")
        return f"<fit: {', '.join(parts)}>"


def _read_data(data, n):
    rows = [[float(Num(v)) for v in row] for row in data]
    if len(rows) < 3 or any(len(row) != n + 1 for row in rows):
        raise ValueError(f"the data must be a list of at least 3 rows (time, {'value' if n == 1 else f'{n} values'})")
    if any(not b[0] > a[0] for a, b in zip(rows, rows[1:])):
        raise ValueError("the times must get larger from row to row")
    return rows


def _likelihood(X, rows):
    """A function of the letters' values that gives (minus the logarithm of the likelihood, the residuals if wanted)."""
    n, count = X.n, X.n + 1 + len(X.letters)
    a, s = X._a, X._spread
    try:
        if n == 1:
            slope = _slope(a[0], 1)
            bend = _simplify(s[0][0] * _slope(slope, 1) / 2 + _slope(a[0], 0))
            f = _float_function([a[0], s[0][0], slope, bend], count)
        else:
            f = _float_function(a + [v for r in s for v in r], count)
    except _NoCode:
        raise ValueError("this has a function that floats can't work with") from None
    steps = [(u[0], v[0] - u[0], u[1:], v[1:]) for u, v in zip(rows, rows[1:])]
    known = _log(2 * _pi)

    def one(letters, keep=None):
        total = 0.0
        for t, h, (x,), (y,) in steps:
            drift, spread, J, c = f(t, x, *letters)
            # The equation with the drift as a line around x can be solved
            z = J * h
            grow = expm1(z) / J if abs(z) > 1e-9 else h
            twice = expm1(2 * z) / (2 * J) if abs(z) > 1e-9 else h
            more = c * ((expm1(z) - z) / (J * J) if abs(z) > 1e-4 else h * h / 2 * (1 + z / 3))
            v = spread * twice
            if not v > 0:
                return float("inf")
            off = y - x - drift * grow - more
            total += _log(v) + off * off / v
            if keep is not None:
                keep.append(off / _root(v))
        return (total + known * len(steps)) / 2

    def several(letters, keep=None):
        total = 0.0
        for t, h, x, y in steps:
            v = f(t, *x, *letters)
            L = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i + 1):
                    rest = v[n + i * n + j] * h - sum(L[i][k] * L[j][k] for k in range(j))
                    if i == j:
                        if not rest > 0:
                            return float("inf")
                        L[i][i] = _root(rest)
                    else:
                        L[i][j] = rest / L[j][j]
            z = []
            for i in range(n):
                z.append((y[i] - x[i] - v[i] * h - sum(L[i][k] * z[k] for k in range(i))) / L[i][i])
                total += 2 * _log(L[i][i]) + z[i] * z[i]
            if keep is not None:
                keep += z
        return (total + n * known * len(steps)) / 2

    def value(letters, keep=None):
        try:
            v = (one if n == 1 else several)(letters, keep)
        except _TROUBLE:
            return float("inf")
        return v if isfinite(v) else float("inf")
    return value


def _lowest(f, x):
    """Where f is lowest near x, with the method of Nelder and Mead."""
    n = len(x)
    corners = [(f(x), x)]
    for i in range(n):
        y = list(x)
        y[i] += 0.2 * abs(y[i]) if y[i] else 0.1
        corners.append((f(y), y))
    for _ in range(400 * n):
        corners.sort(key=lambda c: c[0])
        best, worst = corners[0], corners[-1]
        if worst[0] - best[0] < 1e-9 and all(max(abs(c[1][i] - best[1][i]) for c in corners) <= 1e-5 * (abs(best[1][i]) + 1e-8) for i in range(n)):
            break
        middle = [sum(c[1][i] for c in corners[:-1]) / n for i in range(n)]

        def moved(k):
            y = [m + k * (w - m) for m, w in zip(middle, worst[1])]
            return f(y), y
        new = moved(-1.0)
        if new[0] < best[0]:
            further = moved(-2.0)
            new = further if further[0] < new[0] else new
        elif not new[0] < corners[-2][0]:
            new = moved(-0.5) if new[0] < worst[0] else moved(0.5)
            if not new[0] < worst[0]:
                corners = [best] + [(f(y), y) for y in ([b + (v - b) / 2 for b, v in zip(best[1], c[1])] for c in corners[1:])]
                continue
        corners[-1] = new
    return min(corners, key=lambda c: c[0])


def _bent(f, x):
    """(the slopes of f at x, the matrix of its second derivatives), from values close by."""
    n, steps, middle = len(x), [3e-4 * max(abs(v), 1e-3) for v in x], f(x)

    def at(*moves):
        y = list(x)
        for i, k in moves:
            y[i] += k * steps[i]
        return f(y)
    up, down = [at((i, 1)) for i in range(n)], [at((i, -1)) for i in range(n)]
    slopes = [(a - b) / (2 * s) for a, b, s in zip(up, down, steps)]
    rows = [[0.0] * n for _ in range(n)]
    for i in range(n):
        rows[i][i] = (up[i] + down[i] - 2 * middle) / steps[i] ** 2
        for j in range(i):
            rows[i][j] = rows[j][i] = (at((i, 1), (j, 1)) + at((i, -1), (j, -1)) - at((i, 1), (j, -1)) - at((i, -1), (j, 1))) / (4 * steps[i] * steps[j])
    return slopes, rows


def fit_sde(process, data, guess):
    """Find the letters in a stochastic differential equation from data, with maximum likelihood.

    Parameters
    ----------
    process : ItoProcess
        The equation, with letters for what you don't know.
    data : list
        One path: rows (time, X), or (time, X, Y, ...), in the order of time. The times need not be evenly spaced.
    guess : dict
        {letter: number} with a first guess for each letter. Put in a sign that makes sense, such as a sigma above 0.

    Returns
    -------
    SDEFit
        .values, .errors, .process and more.

    Raises
    ------
    ValueError
        If the arguments don't fit together, or the data can't happen with the guess.
    ArithmeticError
        If the data doesn't fix all of the letters.

    See Also
    --------
    maximum_likelihood : For things that don't depend on each other.
    ItoProcess.simulate : Makes such data.
    fit_report : Curves with errors.

    Notes
    -----
    From one row to the next, X is taken as normal. For one variable, its mean and variance are those of the equation with the drift replaced by a line, so there is no error for
    `ItoProcess.brownian` and `ItoProcess.ornstein_uhlenbeck`. For several variables, and if the diffusion depends on X, the times between the rows must be short
    compared with how fast things change. For a stock, it is better to fit the logarithm of the price, see `ItoProcess.ito`.

    How strong the noise is becomes clear with many rows. What the drift is needs a long time, however many rows there are.

    Examples
    --------
    >>> data = ItoProcess.ornstein_uhlenbeck(2, 5, 1).simulate(200, 5, steps=20000, seed=3)[::10]
    >>> fit = fit_sde(ItoProcess.ornstein_uhlenbeck(), data, {"theta": 1, "m": 0, "sigma": 2})
    >>> fit
    <fit: theta = 1.94 +- 0.15, m = 4.966 +- 0.036, sigma = 0.993 +- 0.017>
    >>> fit.chance() > 0.05
    True
    """
    if not isinstance(process, ItoProcess):
        raise TypeError("the equation must be an ItoProcess with letters, like ItoProcess(lambda t, x, k: -k*x, 1)")
    if not process.letters:
        raise ValueError("this equation has no letters to find")
    if not isinstance(guess, dict) or set(guess) != set(process.letters):
        raise ValueError(f"guess must be a dict with a number for each of the letters {', '.join(process.letters)}")
    rows = _read_data(data, process.n)
    f = _likelihood(process, rows)
    x = [float(Num(guess[s])) for s in process.letters]
    if f(x) == float("inf"):
        raise ValueError("this data can't happen with the numbers in guess. Is some variance 0?")
    for _ in range(6):                                    # started again, since it can get stuck
        before, (height, x) = f(x), _lowest(f, x)
        if before - height < 1e-7:
            break
    n = len(x)
    flat = ArithmeticError("the likelihood is flat there, so the data doesn't fix all of the letters")
    for _ in range(3):                                    # some of Newton's steps for the last digits
        slopes, bends = _bent(f, x)
        move = _solved(bends, slopes)
        if move is None or not all(map(isfinite, move)):
            raise flat
        new = [a - b for a, b in zip(x, move)]
        if not f(new) <= f(x):
            break
        x = new
    _, bends = _bent(f, x)
    errors = []
    for i in range(n):
        column = _solved(bends, [float(i == j) for j in range(n)])
        if column is None or not column[i] > 0:
            raise flat
        errors.append(_root(column[i]))
    residuals = []
    height = -f(x, residuals)

    def short(v, digits):
        return Num(f"{v:.{digits}g}")
    return SDEFit(process, {s: short(v, 8) for s, v in zip(process.letters, x)}, {s: short(e, 4) for s, e in zip(process.letters, errors)}, height, residuals)
