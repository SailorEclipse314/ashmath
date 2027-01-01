"""Stochastic differential equations: Itô's formula, solutions, averages, densities and random paths."""

from ..calculus.float_code import _float_function, _NoCode, _TROUBLE
from ..core.expressions import _call, _Formula, _K, _put, _simplify, _var_names, Expr
from ..core.float_functions import exp as _exp, isfinite, sqrt as _root
from ..core.functions import exp, ln, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import Vector
from ..probability_theory.formulas import _ids
from ..probability_theory.random_variables import expectation, RandomVariable
from ..stochastic_processes.chances import _count_of, _Digits, _done, _positive_number, _randomness
from .ito_formulas import _add_up, _antiderivative, _is_zero, _moved, _named, _polynomial, _slope, _solved_for, _traced, _unknown, _values

__all__ = ["ItoProcess", "ItoDifferential"]


class ItoDifferential:
    """How a function of a random process changes: dY = drift dt + diffusion dW, as ItoProcess.ito finds it.

    Parameters
    ----------
    drift : function
        What goes with dt, a formula in the time, the variables of the process and its letters.
    diffusion : function or list of function
        What goes with dW, one for each Brownian motion if there are several.

    See Also
    --------
    ItoProcess.ito : Makes it.

    Notes
    -----
    If the drift is 0, Y is a martingale: on average it stays what it is.

    Examples
    --------
    >>> stock = ItoProcess(lambda t, S, mu, sigma: mu*S, lambda t, S, mu, sigma: sigma*S)
    >>> d = stock.ito(ln)
    >>> d
    <dY = (mu - sigma**2/2) dt + sigma dW>
    >>> d.drift
    lambda t, S, mu, sigma: mu - sigma**2/2
    """

    def __init__(self, drift, diffusion):
        self.drift, self.diffusion = drift, diffusion

    def __repr__(self):
        rows = self.diffusion if isinstance(self.diffusion, list) else [self.diffusion]
        return f"<dY = {_differential(self.drift, rows)}>"


def _differential(drift, rows):
    """The text "mu*S dt + sigma*S dW"."""
    def factor(f):
        text = f.text
        return f"({text})" if f.tree.op in ("+", "-") else text
    text = "" if _is_number(drift.tree, 0) else ("" if _is_number(drift.tree, 1) else factor(drift) + " ") + "dt"
    for k, f in enumerate(rows):
        if not _is_number(f.tree, 0):
            name = "dW" if len(rows) == 1 else f"dW{k + 1}"
            part = name if _is_number(f.tree, 1) else f"{factor(f)} {name}"
            text += (" - " + part[1:] if part[0] == "-" else " + " + part) if text else part
    return text or "0"


def _is_number(tree, v):
    return tree.op == "c" and tree.args[0] == v


class ItoProcess:
    """A random process that solves a stochastic differential equation dX = drift dt + diffusion dW.

    Parameters
    ----------
    drift : function or number
        A function of the time and of X, such as ``lambda t, x: -x``. With several variables, ``lambda t, x, y: [..., ...]`` gives a list. Names after these are
        letters that can stay letters: ``lambda t, x, mu: mu*x``.
    diffusion : function or number
        The same for the random pushes. With several variables it gives a list of rows: diffusion[i][k] is how much Brownian motion number k pushes variable i.
        A plain list means that one Brownian motion pushes all of them.
    lowest : number or list, optional
        Values that X can't go below, such as 0 for an interest rate. Random paths are kept there if a step goes too far.

    Raises
    ------
    ValueError
        If these can't be written as formulas, or don't fit together.

    See Also
    --------
    ito_integral : Integrals with dW.
    BrownianMotion : The simplest one, with more formulas.
    solve_sde : One path, with the error that you want.
    fit_sde : The letters, from data.
    JumpDiffusion : With sudden jumps too.
    monte_carlo_mean : Averages from random paths.
    DynamicalSystem : Without the random part.

    Notes
    -----
    The equations are meant in the sense of Itô. ItoProcess.from_stratonovich takes the other kind.

    Well-known ones are ready: ``ItoProcess.brownian(drift, sd)``, ``.geometric(mu, sigma)``, ``.ornstein_uhlenbeck(pull, level, sd)``,
    ``.square_root(pull, level, sd)`` (Cox, Ingersoll and Ross), ``.bessel(dimension)`` and ``.heston(...)``. Without numbers, the first three have letters.

    With letters you get formulas. ``.put(mu=2)`` puts numbers in, which everything with numbers needs.

    Examples
    --------
    >>> X = ItoProcess.geometric()
    >>> X
    <dX = X*mu dt + X*sigma dW>
    >>> X.ito(lambda X: X**2)
    <dY = (2*X**2*mu + X**2*sigma**2) dt + 2*X**2*sigma dW>
    >>> X.solution()
    lambda t, W, x0, mu, sigma: x0*exp(t*mu - t*sigma**2/2 + W*sigma)
    >>> X.put(mu="0.1", sigma="0.3").mean(2, start=100)
    122.14027581601698339210719946396741703075809415205

    Something that is pulled back to 0:

    >>> Y = ItoProcess(lambda t, y: -y, 1)
    >>> Y.at(1, start=2)
    <random variable: normal(0.735759, 0.65752)>
    >>> Y.stationary_density()
    lambda y: exp(-y**2)
    >>> Y.fokker_planck()
    lambda t, y: y*partial(p, "y")(t, y) + p(t, y) + partial(p, "y", "y")(t, y)/2
    """

    def __init__(self, drift, diffusion, lowest=None):
        functions = [f for f in (drift, diffusion) if callable(f) and not isinstance(f, Num)]
        names = [_var_names(f) for f in functions]
        if any(len(v) < 2 for v in names):
            raise ValueError("drift and diffusion are functions of the time and of X, like lambda t, x: -x")
        read = []
        for f, what in ((drift, "the drift"), (diffusion, "the diffusion")):
            if callable(f) and not isinstance(f, Num):
                read.append(_traced(f, len(_var_names(f)), what))
            else:
                from .ito_formulas import _trees
                read.append(_trees(f, what))
        a, b = read
        n = len(a) if isinstance(a, list) else len(b) if isinstance(b, list) else 1
        if not isinstance(a, list):
            if n > 1 and _ids(a):
                raise ValueError(f"the drift must give {n} numbers")
            a = [a] * n if n > 1 else [a]
        b = b if isinstance(b, list) else [b]
        rows = [r if isinstance(r, list) else [r] for r in b]
        if len(rows) != n or len({len(r) for r in rows}) != 1 or any(isinstance(v, list) for v in a) or any(isinstance(v, list) for r in rows for v in r):
            raise ValueError(f"the drift has {n} number{'s' * (n > 1)}, so the diffusion needs {n} row{'s' * (n > 1)}")
        if any(len(v) < n + 1 for v in names):
            raise ValueError(f"with {n} variables, the functions need the time and {n} more names")
        self.n, self.motions = n, len(rows[0])
        self.names = names[0][:n + 1] if names else ["t"] + (["x"] if n == 1 else [f"x{k + 1}" for k in range(n)])
        self.letters = list(dict.fromkeys(s for v in names for s in v[n + 1:]))
        if set(self.letters) & set(self.names):
            raise ValueError("the drift and the diffusion need the same names for the variables")
        places = iter([list(range(n + 1)) + [n + 1 + self.letters.index(s) for s in v[n + 1:]] for v in names])
        if callable(drift) and not isinstance(drift, Num):
            p = next(places)
            a = [_moved(v, p) for v in a]
        if callable(diffusion) and not isinstance(diffusion, Num):
            p = next(places)
            rows = [[_moved(v, p) for v in r] for r in rows]
        self._set(a, rows, lowest)

    def _set(self, a, rows, lowest):
        self._a, self._b = [_simplify(v) for v in a], [[_simplify(v) for v in r] for r in rows]
        self._all = self.names + self.letters
        lowest = [lowest] * self.n if not isinstance(lowest, (list, tuple)) else list(lowest)
        if len(lowest) != self.n:
            raise ValueError("lowest needs a value for each variable")
        self.lowest = [None if v is None else Num(v) for v in lowest]
        # b times its transpose: how fast the variances and covariances grow
        self._spread = [[_simplify(_add_up(u * v for u, v in zip(r, s))) for s in self._b] for r in self._b]
        self._fast = None

    @classmethod
    def _made(cls, like, a, rows, names=None, letters=None, lowest=None):
        X = object.__new__(cls)
        X.n, X.motions = len(a), len(rows[0])
        X.names, X.letters = like.names if names is None else names, like.letters if letters is None else letters
        X._set(a, rows, like.lowest if lowest is None else lowest)
        return X

    # ----- ready-made ones -----

    @classmethod
    def brownian(cls, drift=None, sd=None):
        """Brownian motion: dX = mu dt + sigma dW."""
        return cls(lambda t, X, mu, sigma: mu, lambda t, X, mu, sigma: sigma)._with(mu=drift, sigma=sd)

    @classmethod
    def geometric(cls, mu=None, sigma=None):
        """Geometric Brownian motion, the usual model for the price of a stock: dX = mu*X dt + sigma*X dW."""
        return cls(lambda t, X, mu, sigma: mu * X, lambda t, X, mu, sigma: sigma * X)._with(mu=mu, sigma=sigma)

    @classmethod
    def ornstein_uhlenbeck(cls, pull=None, level=None, sd=None):
        """Something that is pulled back to a level: dX = theta*(m - X) dt + sigma dW."""
        return cls(lambda t, X, theta, m, sigma: theta * (m - X), lambda t, X, theta, m, sigma: sigma)._with(theta=pull, m=level, sigma=sd)

    @classmethod
    def square_root(cls, pull, level, sd):
        """A model for interest rates, which stay at 0 or above (Cox, Ingersoll and Ross): dX = pull*(level - X) dt + sd*sqrt(X) dW."""
        k, m, s = Num(pull), Num(level), Num(sd)
        return cls(lambda t, X: k * (m - X), lambda t, X: s * sqrt(X), lowest=0)

    @classmethod
    def bessel(cls, dimension):
        """The distance from the start of a Brownian motion in this many dimensions: dX = (dimension - 1)/(2*X) dt + dW."""
        d = Num(dimension)
        return cls(lambda t, X: (d - 1) / (2 * X), 1, lowest=0)

    @classmethod
    def heston(cls, mu, pull, level, sd, correlation=0):
        """A stock S whose variance v is random too: dS = mu*S dt + sqrt(v)*S dW1, dv = pull*(level - v) dt + sd*sqrt(v) dW, where the two Brownian motions have
        this correlation."""
        mu, k, m, s, r = Num(mu), Num(pull), Num(level), Num(sd), Num(correlation)
        if not -1 <= r <= 1:
            raise ValueError("the correlation must be from -1 to 1")
        other = sqrt(1 - r * r)
        return cls(lambda t, S, v: [mu * S, k * (m - v)], lambda t, S, v: [[S * sqrt(v), 0], [s * r * sqrt(v), s * other * sqrt(v)]], lowest=[0, 0])

    @classmethod
    def from_stratonovich(cls, drift, diffusion, lowest=None):
        """The process for an equation in the sense of Stratonovich, as physics often means it. Its drift gets half of the slope of the diffusion times the
        diffusion."""
        X = cls(drift, diffusion, lowest)
        return cls._made(X, [_simplify(a + c) for a, c in zip(X._a, X._correction())], X._b)

    def _with(self, **values):
        values = {k: v for k, v in values.items() if v is not None}
        return self.put(**values) if values else self

    def put(self, **values):
        """The process with numbers in place of letters: ``X.put(mu=1, sigma="0.2")``."""
        for name in values:
            if name not in self.letters:
                raise ValueError(f"there is no letter {name}" + (f", only {', '.join(self.letters)}" if self.letters else ""))
        rest = [s for s in self.letters if s not in values]
        new = [Expr("x", k) for k in range(self.n + 1)]
        new += [_K(Num(values[s])) if s in values else Expr("x", self.n + 1 + rest.index(s)) for s in self.letters]
        a = [_put(v, new, {}) for v in self._a]
        return ItoProcess._made(self, a, [[_put(v, new, {}) for v in r] for r in self._b], letters=rest)

    def _needs_numbers(self):
        if self.letters:
            raise ValueError(f"this needs numbers. Put them in with .put({', '.join(s + '=...' for s in self.letters)})")

    def _one(self, what="this"):
        if self.n != 1:
            raise ValueError(f"{what} is only for one variable")

    # ----- the equation -----

    @property
    def drift(self):
        """What goes with dt, as a formula, or a list of them."""
        out = [_named(v, self._all) for v in self._a]
        return out[0] if self.n == 1 else out

    @property
    def diffusion(self):
        """What goes with dW, as a formula, or a list of rows."""
        out = [[_named(v, self._all) for v in r] for r in self._b]
        return out[0][0] if self.n == self.motions == 1 else out

    def _read(self, f):
        """The formula of a function of X, or of the time and X, and maybe of letters, in the places of all names."""
        names = _var_names(f)
        letters = []
        while len(names) > self.n and names[-1] in self.letters:
            letters.insert(0, names.pop())
        if len(names) not in (self.n, self.n + 1):
            raise ValueError(f"f must be a function of {', '.join(self.names[1:])}, or of {', '.join(self.names)}")
        tree = _traced(f, len(names) + len(letters), "f")
        if isinstance(tree, list):
            raise ValueError("f must give one number")
        first = 1 if len(names) == self.n else 0
        return _moved(tree, list(range(first, self.n + 1)) + [self._all.index(s) for s in letters])

    def _generator(self, tree):
        """The drift of a function of the process, without the time."""
        n, firsts = self.n, [_slope(tree, k + 1) for k in range(self.n)]
        parts = [a * d for a, d in zip(self._a, firsts)]
        for i in range(n):
            for j in range(n):
                second = _slope(firsts[i], j + 1)
                if not _is_number(second, 0):
                    parts.append(self._spread[i][j] * second / 2)
        return _simplify(_add_up(parts))

    def ito(self, f):
        """Itô's formula: how Y = f(X) or Y = f(t, X) changes, as an ItoDifferential. The drift gets half of the second derivative times diffusion**2."""
        tree = self._read(f)
        drift = _simplify(_slope(tree, 0) + self._generator(tree))
        firsts = [_slope(tree, k + 1) for k in range(self.n)]
        rows = [_named(_simplify(_add_up(d * r[k] for d, r in zip(firsts, self._b))), self._all) for k in range(self.motions)]
        return ItoDifferential(_named(drift, self._all), rows[0] if self.motions == 1 else rows)

    def generator(self, f):
        """How fast the average of f(X) begins to change, as a formula: drift*f' + diffusion**2*f''/2, and the derivative in time if f has the time."""
        return self.ito(f).drift

    def is_martingale(self, f=None):
        """Is f(X) or f(t, X) a fair game, so that its average never changes? Without f, for X itself. It looks if the drift is 0, but not if the averages are
        finite."""
        if f is None:
            return all(_is_zero(a, len(self._all)) for a in self._a)
        tree = self._read(f)
        return _is_zero(_slope(tree, 0) + self._generator(tree), len(self._all), _slope(tree, 0))

    def changed(self, f, inverse):
        """The process Y = f(X), with its own equation. inverse gives X from Y. Both can also have the time as a first input. For one variable."""
        self._one("changed")
        d, back = self.ito(f), self._read(inverse)
        new = [Expr("x", 0), back] + [Expr("x", k) for k in range(2, len(self._all))]
        rows = d.diffusion if isinstance(d.diffusion, list) else [d.diffusion]
        name = _var_names(inverse)
        name = name[1] if len(name) > 1 and name[1] not in self.letters else name[0]
        name = "Y" if name in ("x", self.names[0], *self.letters) else name
        return ItoProcess._made(self, [_put(d.drift.tree, new, {})], [[_put(r.tree, new, {}) for r in rows]], names=[self.names[0], name], lowest=[None])

    def _correction(self):
        """Half of the sum of b[j][k] times the slope of b[i][k] in variable j."""
        return [_simplify(_add_up(self._b[j][k] * _slope(self._b[i][k], j + 1) for j in range(self.n) for k in range(self.motions)) / 2) for i in range(self.n)]

    def stratonovich_drift(self):
        """The drift that the same process has in the sense of Stratonovich, as a formula or a list of them. The diffusion stays the same."""
        out = [_named(_simplify(a - c), self._all) for a, c in zip(self._a, self._correction())]
        return out[0] if self.n == 1 else out

    def girsanov(self, drift):
        """The formula theta with dW = dB - theta dt, for which X has another drift with the Brownian motion B (Girsanov). The chances get the factor
        exp(-integral of theta dW - integral of theta**2/2 dt). For the price of an option, the new drift is the interest rate times the price."""
        self._one("girsanov")
        if self.motions != 1:
            raise ValueError("girsanov is only for one Brownian motion")
        new = self._read(drift) if callable(drift) and not isinstance(drift, Num) else _K(Num(drift))
        return _named(_simplify((self._a[0] - new) / self._b[0][0]), self._all)

    def fokker_planck(self, name="p"):
        """The derivative in time of the density p(t, X), as a formula: minus the slope of drift*p, plus half of the second derivatives of diffusion**2*p. It is also
        called Kolmogorov's forward equation."""
        names = self.names
        p = _unknown(name, names)(*[Expr("x", k) for k in range(self.n + 1)])
        parts = [-_slope(a * p, k + 1) for k, a in enumerate(self._a)]
        parts += [_slope(_slope(self._spread[i][j] * p, i + 1), j + 1) / 2 for i in range(self.n) for j in range(self.n)]
        return _named(_simplify(_add_up(parts)), self._all)

    # ----- exact answers -----

    def solution(self, start=None):
        """X as a formula in the time and W(t), for equations that have one. Without a start, that stays the letter x0. ValueError if X depends on the whole
        path of W, or no formula is found.

        It looks for h with h(X) = h(start) + (something with t) + W, so h is an antiderivative of 1/diffusion."""
        self._one("solution")
        a, b = self._a[0], self._b[0][0]
        if self.motions != 1 or 0 in _ids(b) or _is_number(b, 0):
            raise ValueError("a formula with W(t) needs one Brownian motion, and a diffusion that doesn't change with the time")
        free = _ids(b) - {1}
        rate = _simplify(a / b - _slope(b, 1) / 2)
        if 1 in _ids(rate):
            if not _is_zero(_slope(rate, 1), len(self._all), rate):
                raise ValueError("X depends on the whole path of W, not only on W(t). .at gives its distribution for some of these")
            some, value = next(iter(_values(rate, len(self._all))))
            rate = _simplify(_put(rate, [Expr("x", 0), _K(some[1])] + [Expr("x", k) for k in range(2, len(self._all))], {}))
            if not _ids(rate):                           # it is a rounded number now
                rate = _K(_round_to(value, max(abs(value), Num(1)), Num.precision - 8))
        # From now on the places are t, W, x0 and then the letters
        count = len(self._all)
        shift = [Expr("x", 0), Expr("x", 2)] + [Expr("x", k + 1) for k in range(2, count)]
        if 0 in _ids(rate):
            if _ids(rate) != {0}:
                raise ValueError("with a drift that changes with the time, put numbers in place of the letters first")
            slow = _antiderivative(rate, 0)
            slow = slow - _put(slow, [_K(0)], {})
        else:
            slow = _put(rate, shift, {}) * Expr("x", 0)
        W, x0 = Expr("x", 1), Expr("x", 2) if start is None else _K(Num(start))
        g = _slope(b, 1)
        if 1 not in _ids(g):                             # diffusion g*x + d
            d = _put(_simplify(b - g * Expr("x", 1)), shift, {})
            g = _put(g, shift, {})
            if _is_number(g, 0):
                found = [x0 + d * (slow + W)]
            else:
                shifted = _simplify(d / g)
                found = [(x0 + shifted) * _call("exp", _simplify(g * slow + g * W)) - shifted]
        else:
            if free:
                raise ValueError("no formula was found with these letters. Try it with numbers")
            try:
                h = _antiderivative(1 / b, 1)
                y = _put(h, [_K(0), x0], {}) + slow + W
                found = _solved_for(_simplify(h), 1, y)
            except ValueError as problem:
                raise ValueError(f"no formula was found: {problem}") from None
        names = [self.names[0], "W", "x0"] + self.letters if start is None else [self.names[0], "W"] + self.letters
        for tree in found:
            tree = _simplify(tree)
            if self._solves(tree, x0, shift):
                if start is not None:
                    tree = _put(tree, [Expr("x", 0), W, _K(0)] + [Expr("x", k - 1) for k in range(3, count + 1)], {})
                return _named(tree, names)
        raise ValueError("no formula was found")

    def _solves(self, tree, x0, shift):
        """Does this formula in t, W, x0 begin at x0 and follow the equation?"""
        count = len(self._all) + 1
        inside = [Expr("x", 0), tree] + shift[2:]
        slope = _slope(tree, 1)
        checks = [(_put(tree, [_K(0), _K(0)] + [Expr("x", k) for k in range(2, count)], {}) - x0, x0),
                  (slope - _put(self._b[0][0], inside, {}), slope),
                  (_slope(tree, 0) + _slope(slope, 1) / 2 - _put(self._a[0], inside, {}), _slope(tree, 0))]
        for gap, size in checks:
            values = [(x, v) for x, v in _values(_simplify(gap), count) if x is not None]
            good = [v for x, v in values if abs(v) <= Num(10) ** (15 - Num.precision) * (1 + abs(_value(size, x)))]
            if len(values) < 2 or len(good) < max(2, len(values) // 2):       # outside of the branch it can be wrong
                return False
        return True

    def _start(self, start):
        """The start as a list of Nums."""
        x = [Num(v) for v in start] if isinstance(start, (list, tuple, Vector)) else [Num(start)]
        if len(x) != self.n:
            raise ValueError(f"the start needs {self.n} number{'s' * (self.n > 1)}")
        if not all(v.is_real() for v in x) or any(low is not None and v < low for v, low in zip(x, self.lowest)):
            raise ValueError("the start must be real, and not below the lowest value")
        return x

    def at(self, time, start):
        """X at this time, as a RandomVariable, if it is normal or lognormal: with a drift that is linear in X, and a diffusion that is a number, or a number times X
        if the drift is one too. .density and .sample work for others."""
        self._one("at")
        self._needs_numbers()
        time, (x0,) = _positive_number(time, "the time"), self._start(start)
        a, v = _polynomial(self._a[0], [1]), _polynomial(self._spread[0][0], [1])
        if a is not None and v is not None and max(a, default=(0,)) <= (1,):
            with _Digits():
                rate, push = a.get((1,), Num(0)), a.get((0,), Num(0))
                if set(v) == {(0,)}:
                    grown = exp(rate * time)
                    mean = x0 * grown + (push * (grown - 1) / rate if rate else push * time)
                    spread = v[(0,)] * ((grown ** 2 - 1) / (2 * rate) if rate else time)
                    out = mean, sqrt(spread)
                elif set(v) == {(2,)} and not push and x0:
                    out = ln(abs(x0)) + (rate - v[(2,)] / 2) * time, sqrt(v[(2,)] * time)
                else:
                    out = None
            if out is not None and set(v) == {(0,)}:
                return RandomVariable.normal(out[0] + 0, out[1] + 0)
            if out is not None:
                X = RandomVariable.lognormal(out[0] + 0, out[1] + 0)
                return X if x0 > 0 else -X
        raise ValueError("X is neither normal nor lognormal here. .density gives its density, .expected averages, and .sample random values")

    def _moment_rows(self, wanted):
        """All powers of the variables whose averages are needed for the wanted ones, and the matrix that says how they change. None if that has no end."""
        n, places = self.n, list(range(1, self.n + 1))
        a = [_polynomial(v, places) for v in self._a]
        s = [[_polynomial(v, places) for v in r] for r in self._spread]
        if any(p is None for p in a) or any(p is None for r in s for p in r):
            return None
        powers, most = list(wanted), 8 + 2 * max(map(sum, wanted))
        place, changes = {p: k for k, p in enumerate(powers)}, []

        def add(row, p, lower, poly, factor):
            """Adds factor times the derivative of x**p in the variables lower times a polynomial."""
            p = list(p)
            for i in lower:
                factor *= p[i]
                p[i] -= 1
            if factor:
                for q, v in poly.items():
                    key = tuple(i + j for i, j in zip(p, q))
                    row[key] = row.get(key, Num(0)) + factor * v
        for p in powers:                                 # the list grows on the way
            row = {}
            for i in range(n):
                if p[i]:
                    add(row, p, [i], a[i], Num(1))
                for j in range(n):
                    if p[i] and p[j] - (i == j) > 0:
                        add(row, p, [i, j], s[i][j], Num("0.5"))
            for key in row:
                if key not in place:
                    if sum(key) > most or len(powers) > 400:
                        return None
                    place[key] = len(powers)
                    powers.append(key)
            changes.append(row)
        return powers, [[row.get(p, Num(0)) for p in powers] for row in changes]

    def expected(self, f, time, start):
        """The average of f(X) at this time. It is exact if f is a polynomial and the averages that it needs depend on finitely many
        others, as with a drift that is linear in X and a diffusion**2 that is at most quadratic. For one variable that is
        normal or lognormal it is an integral. ValueError for all others, where monte_carlo_mean can help."""
        self._needs_numbers()
        time, x0 = _positive_number(time, "the time", zero=True), self._start(start)
        try:
            tree = self._read(f)
        except ValueError:                               # it can still be something that random variables know, such as largest(X, 0)
            if self.n > 1 or not time:
                raise
            X = self.at(time, x0)
            return expectation(f(X) if len(_var_names(f)) == 1 else f(time, X))
        tree = _simplify(_put(tree, [_K(time)] + [Expr("x", k) for k in range(1, self.n + 1)], {}))
        poly = _polynomial(tree, list(range(1, self.n + 1)))
        if poly is not None:
            found = self._averages(poly, time, x0)
            if found is not None:
                return found
        if self.n == 1:
            try:
                X = self.at(time, x0) if time else x0[0]
            except ValueError:
                X = None
            if X is not None:
                g = _Formula(_put(tree, [_K(0), Expr("x", 0)], {}), ["x"])
                return expectation(_in_variable(g, X)) if time else g(X)
        raise ValueError("there is no formula for this average. Try monte_carlo_mean(f, lambda count: X.sample(time, start, count))")

    def _averages(self, poly, time, x0):
        if not poly:
            return Num(0)
        found = self._moment_rows(poly)
        if found is None:
            return None
        from ..linear_algebra.decompositions import expm
        powers, rows = found
        with _Digits(20):
            E = expm(Matrix([[v * time for v in r] for r in rows])).entries if time else Matrix.identity(len(rows)).entries
            begin = []
            for p in powers:
                v = Num(1)
                for x, k in zip(x0, p):
                    v *= x ** k
                begin.append(v)
            place = {p: k for k, p in enumerate(powers)}
            out = sum((c * sum((e * b for e, b in zip(E[place[p]], begin)), Num(0)) for p, c in poly.items()), Num(0))
        return _done(out)

    def mean(self, time, start):
        """The average of X at this time, a Num or a Vector."""
        out = []
        for k in range(self.n):
            poly = {tuple(int(i == k) for i in range(self.n)): Num(1)}
            self._needs_numbers()
            v = self._averages(poly, _positive_number(time, "the time", zero=True), self._start(start))
            if v is None:
                raise ValueError("there is no formula for this average, because it depends on endlessly many others")
            out.append(v)
        return out[0] if self.n == 1 else Vector(out)

    def variance(self, time, start):
        """The variance of X at this time, or the Matrix of the covariances."""
        time, x0, n = _positive_number(time, "the time", zero=True), self._start(start), self.n
        m = [self.mean(time, start)] if n == 1 else list(self.mean(time, start))
        rows = [[Num(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                v = self._averages({tuple((k == i) + (k == j) for k in range(n)): Num(1)}, time, x0)
                if v is None:
                    raise ValueError("there is no formula for this variance")
                rows[i][j] = rows[j][i] = v - m[i] * m[j]
        return rows[0][0] if n == 1 else Matrix(rows)

    # ----- the long run, and where it gets first -----

    def _timeless(self):
        self._one()
        if any(0 in _ids(v) for v in (self._a[0], self._spread[0][0])):
            raise ValueError("this needs a drift and a diffusion that don't change with the time")

    def _push(self):
        return _simplify(2 * self._a[0] / self._spread[0][0])

    def stationary_density(self):
        """The density in the long run, as a formula, but for a constant factor: exp(antiderivative of 2*drift/diffusion**2)/diffusion**2. If its integral is infinite,
        there is no long run."""
        self._timeless()
        self._needs_numbers()
        try:
            power = _antiderivative(self._push(), 1)
        except ValueError:
            raise ValueError("no formula was found for the long run") from None
        spread = self._spread[0][0]
        tree = _call("exp", _simplify(power))
        tree = _simplify(tree if not _ids(spread) else tree / spread)
        return _named(_put(tree, [_K(0), Expr("x", 0)], {}), [self.names[1]])

    def stationary(self, lower=None, upper=None):
        """X in the long run, as a RandomVariable. lower and upper are the ends of where it lives, everywhere from the lowest value on if you leave them out."""
        from ..calculus.series import inf
        f = self.stationary_density()
        low = lower if lower is not None else -inf if self.lowest[0] is None else self.lowest[0]
        high = inf if upper is None else upper
        a, v = _polynomial(self._a[0], [1]), _polynomial(self._spread[0][0], [1])
        if a and v and lower is None and upper is None and set(v) == {(0,)} and set(a) <= {(0,), (1,)} and a.get((1,), Num(0)) < 0:
            rate = -a[(1,)]
            return RandomVariable.normal(a.get((0,), Num(0)) / rate, sqrt(v[(0,)] / (2 * rate)))
        try:
            return RandomVariable(f, on=(low, high))
        except (ArithmeticError, ValueError):
            raise ValueError("the integral of the density is infinite, so there is no long run") from None

    def _side(self, x, end, digits):
        """For the way between x and one end: the integral of the scale function's slope, and that of 2 * exp(-power) / diffusion**2 times its integral from the end.

        The slope is exp(power), with power 0 at x. Everything that is added is above 0, so nothing is lost even if the sizes are very different."""
        push, spread = (_named(_put(t, [_K(0), Expr("x", 0)], {}), ["x"]) for t in (self._push(), self._spread[0][0]))
        nodes, table = _cumulative_rule(16)
        way = end - x
        trouble = ValueError("the diffusion must be above 0 from low to high, also at the ends, and the numbers there not too large")

        def read(a, b):
            """Drift and diffusion on a piece, and how much the power changes there."""
            places = [x + way * (a + (b - a) * t) for t in nodes]
            pushes, sizes = [push(y) * way * (b - a) for y in places], [spread(y) for y in places]
            if any(v.imag or v <= 0 for v in sizes) or any(v.imag for v in pushes):
                raise trouble
            return a, b, pushes, sizes
        try:
            if not spread(end) > 0 or not spread(x) > 0:
                raise trouble
            push(end)
            pieces, waiting = [], [(Num(k) / 4, Num(k + 1) / 4) for k in range(3, -1, -1)]
            while waiting:
                a, b = waiting.pop()
                piece = read(a, b)
                if max(abs(v) for v in piece[2]) > 4:
                    waiting += [((a + b) / 2, b), (a, (a + b) / 2)]
                else:
                    pieces.append(piece)
                if len(pieces) + len(waiting) > 4000:
                    raise trouble
            before = None
            for _ in range(6):
                power, rows = Num(0), []
                for a, b, pushes, sizes in pieces:
                    powers = [power - _product(row, pushes) for row in table]
                    power = powers.pop()
                    rows.append((abs(way) * (b - a), [exp(v) for v in powers], sizes))
                total, times = Num(0), Num(0)
                for wide, slopes, sizes in reversed(rows):
                    whole = _product(table[-1], slopes)
                    sums = [total + wide * (whole - _product(row, slopes)) for row in table[:-1]]
                    times += wide * _product(table[-1], [2 * v / (e * d) for v, e, d in zip(sums, slopes, sizes)])
                    total += wide * whole
                now = total, times
                if before and all(abs(v - w) <= v * Num(10) ** -digits for v, w in zip(now, before)):
                    return now
                before = now
                pieces = [read(*half) for a, b, *_ in pieces for half in ((a, (a + b) / 2), ((a + b) / 2, b))]
        except ArithmeticError:
            pass
        raise trouble

    def _sides(self, high, low, start):
        x, high, low = self._between(high, low, start)
        self._timeless()
        self._needs_numbers()
        old = Num.precision
        try:
            Num.precision = 24
            return self._side(x, high, 16), self._side(x, low, 16)
        finally:
            Num.precision = old

    def _between(self, high, low, start):
        (x,), high, low = self._start(start), Num(high), Num(low)
        if not low < x < high:
            raise ValueError("the start must be between the two places")
        return x, high, low

    def chance_before(self, high, low, start):
        """The chance to get to high before it gets to low, with 15 digits."""
        (up, _), (down, _) = self._sides(high, low, start)
        return Num(f"{down / (up + down):.15}")

    def time_between(self, high, low, start):
        """How long it takes on average to get to one of these two places, with 15 digits."""
        (up, first), (down, second) = self._sides(high, low, start)
        return Num(f"{(down * first + up * second) / (up + down):.15}")

    # ----- in floats -----

    def _code(self):
        """(drift and diffusion as one fast function, the same with what Milstein's method needs or None)."""
        self._needs_numbers()
        if self._fast is None:
            trees = self._a + [v for r in self._b for v in r]
            try:
                plain, more = _float_function(trees, self.n + 1), None
                if self.motions == self.n and all(_is_number(self._b[i][k], 0) or i == k for i in range(self.n) for k in range(self.n)) and \
                        all(_ids(self._b[i][i]) <= {0, i + 1} for i in range(self.n)):
                    extra = [_simplify(self._b[i][i] * _slope(self._b[i][i], i + 1) / 2) for i in range(self.n)]
                    more = _float_function(self._a + [self._b[i][i] for i in range(self.n)] + extra, self.n + 1)
            except _NoCode:
                raise ValueError("this has a function that random paths can't work with") from None
            self._fast = plain, more
        return self._fast

    def _stepper(self, method):
        if method in ("implicit", "tamed"):
            from ..stochastic_differential_equations.methods import _stepping
            return _stepping(self, method)
        plain, more = self._code()
        if method not in (None, "euler", "milstein"):
            raise ValueError('method must be "euler", "milstein", "implicit" or "tamed"')
        if method == "milstein" and more is None:
            raise ValueError("Milstein's method needs a Brownian motion of its own for each variable")
        n, m, low = self.n, self.motions, [None if v is None else float(v) for v in self.lowest]
        bounded = any(v is not None for v in low)

        def kept(x):
            return [v if b is None or v > b else b for v, b in zip(x, low)] if bounded else x

        def euler(t, x, h, w):
            v = plain(t, *x)
            return kept([x[i] + v[i] * h + sum([v[n + i * m + k] * w[k] for k in range(m)]) for i in range(n)])

        def milstein(t, x, h, w):
            v = more(t, *x)
            return kept([x[i] + v[i] * h + v[n + i] * w[i] + v[2 * n + i] * (w[i] * w[i] - h) for i in range(n)])

        def careful(t, x, h, w):
            """Where the slope of the diffusion is infinite, such as sqrt(x) at 0, Euler's method still works."""
            try:
                return milstein(t, x, h, w)
            except _TROUBLE:
                return euler(t, x, h, w)
        return euler if method == "euler" or more is None else careful

    def _walk(self, step, x, h, steps, rng, keep=None):
        size, gauss, motions = _root(h), rng.gauss, range(self.motions)
        try:
            for k in range(steps):
                x = step(k * h, x, h, [gauss(0.0, size) for _ in motions])
                if keep is not None:
                    keep.append(((k + 1) * h, *x))
        except _TROUBLE:
            raise ArithmeticError(f"the path came to a place where the equation has no value, {x[0] if self.n == 1 else tuple(x)}. More steps can help, or a "
                                  "lowest value") from None
        if not all(map(isfinite, x)):
            raise ArithmeticError("the path gets infinitely large. More steps can help")
        return x

    def simulate(self, time, start, steps=1000, seed=None, method=None):
        """A random path: a list of (time, X) for this many steps and the start, or (time, X, Y, ...), as floats.

        method is "euler" or "milstein", which is more exact: its error gets 4 times smaller with 4 times as many steps, not 2 times. It is used if you leave this
        out, unless one Brownian motion pushes several variables. "implicit" is for stiff equations and "tamed" for drifts that grow quickly, as in solve_sde."""
        step, steps = self._stepper(method), _count_of(steps, "steps", 1)
        x, h = [float(v) for v in self._start(start)], float(_positive_number(time, "the time")) / steps
        out = [(0.0, *x)]
        self._walk(step, x, h, steps, _randomness(seed), out)
        return out

    def sample(self, time, start, count, steps=100, seed=None, method=None):
        """Random values of X at this time, from this many paths, as a list of floats, or of tuples."""
        step, steps = self._stepper(method), _count_of(steps, "steps", 1)
        x, h, rng = [float(v) for v in self._start(start)], float(_positive_number(time, "the time")) / steps, _randomness(seed)
        ends = [self._walk(step, x, h, steps, rng) for _ in range(_count_of(count, "count", 1))]
        return [v[0] for v in ends] if self.n == 1 else [tuple(v) for v in ends]

    def density(self, time, start, lower, upper, cells=400):
        """The density of X at this time, from the Fokker-Planck equation: a list of (place, density), as floats, with about 3 digits.

        It is worked out from lower to upper, and nothing gets out there. So choose them far enough away. start is a number, or a function that is the density at
        the beginning."""
        self._one("density")
        self._needs_numbers()
        end, low, high = float(_positive_number(time, "the time")), float(Num(lower)), float(Num(upper))
        n = _count_of(cells, "cells", 20)
        if not low < high:
            raise ValueError("lower must be below upper")
        h = (high - low) / n
        middles, sides = [low + (k + 0.5) * h for k in range(n)], [low + k * h for k in range(1, n)]
        spread, begin = self._spread[0][0], 0.0
        fast = _float_function([_simplify(self._a[0] - _slope(spread, 1) / 2), spread], 2)
        if callable(start) and not isinstance(start, Num):
            p = [float(Num(start(Num(x)))) for x in middles]
        else:
            x0 = float(self._start(start)[0])
            if not low < x0 < high:
                raise ValueError("the start must be between lower and upper")
            speed = fast(0.0, x0)[1]
            # After a very short time it is still normal. This is where the grid begins to see it.
            begin = min((2 * h) ** 2 / speed if speed > 0 else end / 10, end / 10)
            sd = max(_root(speed * begin), h)
            p = [_exp(-((x - x0) / sd) ** 2 / 2) if abs(x - x0) < 38 * sd else 0.0 for x in middles]
        total = sum(p) * h
        if not total > 0:
            raise ValueError("the density at the start must be above 0 somewhere")
        p, changing = [v / total for v in p], 0 in _ids(self._a[0]) | _ids(spread)

        def flows(t):
            """How much goes from each cell to the next one and back (Chang and Cooper). These are never negative."""
            right, left = [], []
            for x in sides:
                push, v = fast(t, x)
                v = v / 2
                w = push * h / v if v > 0 else float("inf") if push > 0 else float("-inf") if push else 0.0
                if abs(w) < 1e-9:
                    right.append(v / h ** 2)
                    left.append(v / h ** 2)
                elif abs(w) > 600:
                    right.append(max(push, 0.0) / h)
                    left.append(max(-push, 0.0) / h)
                else:
                    right.append(push / h / (1 - _exp(-w)))
                    left.append(push / h / (_exp(w) - 1))
            return right, left

        def implicit(p, s, right, left):
            """p after a time s, from (1 - s M) new = p, by Thomas's method."""
            up, out = [], []
            for k in range(n):
                here = 1 + s * ((right[k] if k < n - 1 else 0) + (left[k - 1] if k else 0))
                if k:
                    f = -s * right[k - 1]
                    here -= f * up[-1]
                    out.append((p[k] - f * out[-1]) / here)
                else:
                    out.append(p[k] / here)
                up.append(-s * left[k] / here if k < n - 1 else 0.0)
            for k in range(n - 2, -1, -1):
                out[k] -= up[k] * out[k + 1]
            return out
        steps, t = 200, begin
        try:
            both = flows(t)
            # Small steps first, since the start is sharp. Two half steps and a whole one together have an error of the second order.
            ends = [begin + (end - begin) * (k / steps) ** 2 for k in range(1, steps + 1)]
            for new in ends:
                s = new - t
                first = flows(t + s / 2) if changing else both
                second = flows(new) if changing else both
                half = implicit(implicit(p, s / 2, *first), s / 2, *second)
                whole = implicit(p, s, *second)
                p = [2 * u - v for u, v in zip(half, whole)]
                t = new
        except _TROUBLE:
            raise ValueError("the equation has no value somewhere between lower and upper") from None
        return [(x, max(v, 0.0)) for x, v in zip(middles, p)]

    def __repr__(self):
        rows = [f"d{name} = {_differential(_named(a, self._all), [_named(v, self._all) for v in r])}" for name, a, r in zip(self.names[1:], self._a, self._b)]
        return f"<{', '.join(rows)}>"


def _value(tree, x):
    from ..core.expressions import _evaluate
    try:
        return Num(_evaluate(tree, x, {}))
    except (ArithmeticError, ValueError):
        return Num(0)


def _in_variable(g, X):
    """g(X) as a random variable."""
    return RandomVariable._of_tree(_simplify(_put(g.tree, [X._tree], {})), X._sources)


def _product(a, b):
    return sum((v * w for v, w in zip(a, b)), Num(0))


def _cumulative_rule(n):
    """(n places between 0 and 1, and a table that gives the integrals from 0 to each of them and to 1 from the values there)."""
    from ..calculus.quadrature import gauss_rule
    places, weights = gauss_rule("legendre", n)

    def polynomials(t):
        out = [Num(1), t]
        for k in range(1, n):
            out.append(((2 * k + 1) * t * out[k] - k * out[k - 1]) / (k + 1))
        return out
    known = [polynomials(t) for t in places]
    table = []
    for t in [*places, Num(1)]:
        p = polynomials(t)
        areas = [t + 1] + [p[k + 1] - p[k - 1] for k in range(1, n)]
        table.append([w * _product(areas, q) / 4 for w, q in zip(weights, known)])
    return [(t + 1) / 2 for t in places], table
