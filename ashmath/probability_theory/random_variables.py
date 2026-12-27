"""Random variables that you can add, multiply and compare, and the chances of events."""

from ..calculus.series import inf, _Infinity
from ..core.expressions import _as_expr, _call, _evaluate, _Formula, _simplify, Expr
from ..core.functions import exp, ln, sqrt
from ..core.num import I, Num
from ..core.precision import _round_to, _whole_number
from ..core.state import _WithUnits
from ..number_theory.combinatorics import binomial as _choose
from . import laws as L
from .engine import (
    _chance, _changed, _compared, _density, _ENOUGH, _event_ids, _groups, _joined, _mean, _merged, _NUMERIC, _only,
    _opposite, _range, _Run, _simple_law, _simplify_unless_extreme, _Source, _true, _with_values)
from .formulas import _count_of, _ids, _linear_parts

__all__ = ["RandomVariable", "Event", "probability", "expectation", "largest", "smallest"]

_SHOWN = 12                       # digits of answers that took an integral


class _more_digits:
    """with _more_digits(): work with 20 more digits."""

    def __enter__(self):
        self.old = Num.precision
        Num.precision += 20

    def __exit__(self, *error):
        Num.precision = self.old


def _answer(found):
    """(value, whether all digits are right) as a number with the digits that are right."""
    value, exact = found
    value = Num(value)
    return value + 0 if exact else _round_to(value, abs(value), min(_SHOWN, Num.precision))


def _worked_out(f, *args):
    with _more_digits():
        found = f(*args)
    return _answer(found)


def _end(x):
    """An end of a range: None if it's infinite."""
    return None if isinstance(x, _Infinity) else Num(x)


def _shown_end(x, sign):
    return x if x is not None else inf if sign > 0 else -inf


class Event:
    """Something that happens or not, such as X > 3. You get one by comparing random variables.

    Parameters
    ----------
    condition : tuple
        How it is written inside. Compare random variables instead of making one yourself.
    sources : dict
        The independent parts that it depends on.

    See Also
    --------
    RandomVariable : What you compare.
    probability : The chance of an event.

    Notes
    -----
    Join events with ``&`` (both), ``|`` (at least one) and ``~`` (not), with brackets around each comparison:
    ``(X > 1) & (Y < 2)``. Python can't do that for ``1 < X < 2``, so write ``(1 < X) & (X < 2)``.

    Examples
    --------
    >>> X = RandomVariable.die()
    >>> even, high = (X == 2) | (X == 4) | (X == 6), X >= 4
    >>> even.probability(), even.probability(given=high)
    (Num('0.5'), Num('0.66666666666666666666666666666666666666666666666667'))
    >>> even.is_independent(X <= 4), even.is_independent(high)
    (True, False)
    """

    def __init__(self, condition, sources):
        self._condition, self._sources = condition, sources

    def __and__(self, other):
        return self._with("and", other)

    def __or__(self, other):
        return self._with("or", other)

    __rand__, __ror__ = __and__, __or__

    def _with(self, op, other):
        if isinstance(other, bool):
            other = Event(other, {})
        if not isinstance(other, Event):
            return NotImplemented
        return Event(_joined(op, [self._condition, other._condition]), {**self._sources, **other._sources})

    def __invert__(self):
        return Event(_opposite(self._condition), self._sources)

    def __bool__(self):
        raise TypeError("an event isn't true or false until it happens. Join events with & and | and ~, put brackets around "
                        "each, and write (1 < X) & (X < 2) in place of 1 < X < 2")

    def __repr__(self):
        return f"<event with probability {_short_number(self.probability())}>"

    def probability(self, given=None):
        """The chance that it happens, or that it does when you know that another event did. The same as
        probability(event, given)."""
        return probability(self, given)

    def is_independent(self, other):
        """Does knowing one of the two events change nothing for the other: P(A and B) = P(A) P(B)?"""
        if not _shared_sources(self, other):
            return True
        both, a, b = probability(self & other), self.probability(), other.probability()
        return abs(both - a * b) <= Num(10) ** -10 * max(both, a * b)


def _short_number(p):
    return str(p) if len(str(p)) <= 12 else f"{float(p):.6g}"


def _shared_sources(A, B):
    first = {k for v in _used(A) for k in A._sources[v].ids}
    return bool(first & {k for v in _used(B) for k in B._sources[v].ids})


def _used(thing):
    """The variables that an event or a random variable really depends on."""
    return _event_ids(thing._condition) if isinstance(thing, Event) else _ids(thing._tree)


class RandomVariable(_WithUnits):
    """A random number that you can calculate with: add, multiply, compare, or put into functions.

    Parameters
    ----------
    chances : dict or function
        For separate values, ``{value: chance}``. For a continuous variable, its density: a function of x. It
        doesn't have to add up to 1, because it is divided by its total.
    on : tuple, optional
        For a density, from where to where it lives, such as (0, inf). Everywhere if you leave it out.
    breaks : list of number, optional
        For a density, where it jumps or has corners or narrow peaks.

    Raises
    ------
    ValueError
        If a chance is below 0, or all are 0.

    See Also
    --------
    probability : The chance of an event, also given another one.
    expectation : The mean, also given an event.
    JointDistribution : Several variables that depend on each other.
    normal_pdf, binomial_pmf : The distributions as functions of numbers.

    Notes
    -----
    Ready-made ones are RandomVariable.normal(mean, sd), .uniform(a, b), .exponential(scale),
    .gamma(shape, scale), .beta(a, b), .chi_square(df), .t(df), .f(df1, df2), .cauchy(middle, scale),
    .laplace(middle, scale), .logistic(middle, scale), .lognormal(mean, sd), .weibull(shape, scale),
    .pareto(shape, low), .die(sides), .coin(p), .binomial(n, p), .poisson(mean), .geometric(p),
    .negative_binomial(successes, p), .hypergeometric(total, good, drawn) and .discrete_uniform(a, b).

    Every variable that you make is independent of the others, and what you calculate from it depends on
    it: ``X - X`` is always 0, but ``X - Y`` isn't. Two independent ones with the same distribution are
    ``X, Y = X.copies(2)``.

    ``X + Y``, ``2*X``, ``X**2``, ``X/Y``, ``exp(X)``, ``abs(X)`` and `largest` give random variables, and
    ``X > 3``, ``X == Y`` and so on give an `Event`. Because == makes an event, use ``is`` to see if two
    names are the same variable.

    Chances and means come from exact formulas where there is one, and have all digits of Num.precision
    then. Else they are added up or integrated, and have 12 digits. Up to four independent continuous
    variables can be mixed in ways that have no formula, but more than two can take long.

    Examples
    --------
    Two dice:

    >>> X, Y = RandomVariable.die(), RandomVariable.die()
    >>> probability(X + Y == 7), probability(X + Y >= 10, given=X == 6)
    (Num('0.16666666666666666666666666666666666666666666666667'), Num('0.5'))
    >>> (X * Y).mean(), (X + X).variance(), (X + Y).variance()
    (Num('12.25'), Num('11.666666666666666666666666666666666666666666666667'), Num('5.8333333333333333333333333333333333333333333333333'))

    Two heights:

    >>> A, B = RandomVariable.normal(180, 7), RandomVariable.normal(167, 6)
    >>> A - B
    <random variable: normal(13, 9.21954)>
    >>> probability(A < B)
    Num('0.079262758614477599021443595237894036793362023034938')

    One of your own, with a density:

    >>> X = RandomVariable(lambda x: x*(1 - x), on=(0, 1))
    >>> X.mean(), X.pdf(0.5), probability(X**2 < 0.25)
    (Num('0.5'), Num('1.5'), Num('0.5'))

    The moment generating function, whose derivatives at 0 are the mean, the mean square and so on:

    >>> M = RandomVariable.exponential(2).moment_generating_function()
    >>> M
    lambda t: 1/(1 - 2*t)
    >>> derivative(M, 2)(0)
    Num('8')
    """

    def __init__(self, chances, on=None, breaks=()):
        if isinstance(chances, dict):
            if on is not None or breaks:
                raise ValueError("on and breaks are only for a density")
            found = {}
            for x, p in chances.items():
                x, p = Num(x), Num(p)
                if not x.is_real() or not p.is_real() or p < 0:
                    raise ValueError("the values must be real, and the chances 0 or more")
                found[x] = found.get(x, Num(0)) + p
            total = sum(found.values(), Num(0))
            if not total:
                raise ValueError("the chances can't all be 0")
            if abs(total - 1) > Num("1e-9"):
                raise ValueError(f"the chances add up to {_short_number(total)}, not to 1")
            law = L.Table({x: p / total for x, p in found.items()} if total != 1 else found)
        elif callable(chances):
            low, high = (_end(x) for x in (on if on is not None else (-inf, inf)))
            if low is not None and high is not None and not low < high:
                raise ValueError("on must go from a lower number to a higher one")
            law = _numeric(lambda: L.Density(chances, low, high, [Num(x) for x in breaks]))
        else:
            raise TypeError("give a dict of values and their chances, or a density")
        self._start(law)

    def _start(self, law):
        source = _Source(law)
        self._tree, self._sources = source.trees()[0], {source.ids[0]: source}

    @classmethod
    def _of_law(cls, law):
        X = object.__new__(cls)
        X._start(law)
        return X

    @classmethod
    def _of_tree(cls, tree, sources):
        X = object.__new__(cls)
        X._tree, X._sources = tree, sources
        return X

    # ---- ready-made ones ----

    @classmethod
    def normal(cls, mean=0, sd=1):
        """The bell curve. sd is the standard deviation."""
        return cls._of_law(L.Normal(mean, sd))

    @classmethod
    def uniform(cls, a=0, b=1):
        """Any number from a to b, all equally likely."""
        return cls._of_law(L.Uniform(a, b))

    @classmethod
    def exponential(cls, scale=1):
        """The time until something happens that can happen at any moment. scale is the mean, 1/rate."""
        return cls._of_law(L.Gamma(1, scale))

    @classmethod
    def gamma(cls, shape, scale=1):
        """The gamma distribution, whose mean is shape times scale."""
        return cls._of_law(L.Gamma(shape, scale))

    @classmethod
    def chi_square(cls, df):
        """The sum of the squares of df independent standard normal variables."""
        return cls._of_law(L.Gamma(L.D._positive(df, "df") / 2, 2, "chi_square"))

    @classmethod
    def beta(cls, a, b):
        """The beta distribution from 0 to 1, whose mean is a/(a + b)."""
        return cls._of_law(L.Beta(a, b))

    @classmethod
    def t(cls, df):
        """Student's t distribution."""
        return cls._of_law(L.T(df))

    @classmethod
    def f(cls, df1, df2):
        """The F distribution, for the ratio of two variances."""
        return cls._of_law(L.F(df1, df2))

    @classmethod
    def cauchy(cls, middle=0, scale=1):
        """The Cauchy distribution, which has no mean: the average of many is spread out as much as one."""
        return cls._of_law(L.Cauchy(middle, scale))

    @classmethod
    def laplace(cls, middle=0, scale=1):
        """An exponential distribution to both sides of the middle."""
        scale = L.D._positive(scale, "scale")
        size, side = cls.exponential(), cls({-1: "0.5", 1: "0.5"})
        return Num(middle) + scale * side * size

    @classmethod
    def logistic(cls, middle=0, scale=1):
        """The logistic distribution, whose cdf is 1/(1 + e**(-(x - middle)/scale))."""
        U = cls.uniform()
        return Num(middle) - L.D._positive(scale, "scale") * ln(1 / U - 1)

    @classmethod
    def lognormal(cls, mean=0, sd=1):
        """e to the power of a normal variable. mean and sd are those of the normal one."""
        return exp(cls.normal(mean, sd))

    @classmethod
    def weibull(cls, shape, scale=1):
        """The Weibull distribution, for how long things last. With shape 1 it is exponential."""
        with _more_digits():
            return L.D._positive(scale, "scale") * cls.exponential() ** (1 / L.D._positive(shape, "shape"))

    @classmethod
    def pareto(cls, shape, low=1):
        """The Pareto distribution, for incomes and other things with a few huge ones: P(X > x) = (low/x)**shape."""
        with _more_digits():
            return L.D._positive(low, "low") * exp(cls.exponential(1 / L.D._positive(shape, "shape")))

    @classmethod
    def discrete_uniform(cls, a, b):
        """A whole number from a to b, all equally likely."""
        a, b = _whole_number(a, "a"), _whole_number(b, "b")
        if not 0 <= b - a <= 10**5:
            raise ValueError("this needs whole numbers a <= b that are at most 100,000 apart")
        with _more_digits():
            p = Num(1) / (b - a + 1)
        return cls._of_law(L.Table({Num(k): p for k in range(a, b + 1)}, f"discrete_uniform({a}, {b})"))

    @classmethod
    def die(cls, sides=6):
        """A die: 1 to 6, or to the number of sides."""
        X = cls.discrete_uniform(1, sides)
        X._law_of_source().text = f"die({sides})"
        return X

    @classmethod
    def coin(cls, p="0.5"):
        """1 with chance p, and else 0."""
        return cls._of_law(L.Binomial(1, p))

    @classmethod
    def binomial(cls, n, p):
        """How many of n independent tries succeed, if each does with chance p."""
        return cls._of_law(L.Binomial(n, p))

    @classmethod
    def poisson(cls, mean):
        """How many events there are, if they happen on their own and you know the mean."""
        return cls._of_law(L.Poisson(mean))

    @classmethod
    def geometric(cls, p):
        """How many tries it takes until the first success: 1, 2, 3 and so on."""
        return 1 + cls._of_law(L.NegativeBinomial(1, p))

    @classmethod
    def negative_binomial(cls, successes, p):
        """How many tries fail before there are this many successes."""
        return cls._of_law(L.NegativeBinomial(successes, p))

    @classmethod
    def hypergeometric(cls, total, good, drawn):
        """How many good ones there are among those that you draw, without putting them back."""
        total, good, drawn = (_whole_number(v, "hypergeometric") for v in (total, good, drawn))
        if not (0 <= good <= total and 0 <= drawn <= total):
            raise ValueError("good and drawn must be from 0 to total")
        low, high = max(0, drawn - (total - good)), min(good, drawn)
        if high - low > 5000:
            raise ValueError("this has too many values")
        with _more_digits():
            all_ = Num(_choose(total, drawn))
            chances = {Num(k): Num(_choose(good, k)) * _choose(total - good, drawn - k) / all_ for k in range(low, high + 1)}
        return cls._of_law(L.Table(chances, f"hypergeometric({total}, {good}, {drawn})"))

    def copies(self, n):
        """A list of n variables with the same distribution, that are independent of each other and of this one."""
        out = []
        for _ in range(_whole_number(n, "n")):
            known, sources = {}, {}
            for v in _ids(self._tree):
                old = self._sources[v]
                if id(old) not in known:
                    known[id(old)] = new = _again(old)
                    sources.update({k: new for k in new.ids})
            change = {a: Expr("x", b) for old_id, new in known.items()
                      for a, b in zip(next(s for s in self._sources.values() if id(s) == old_id).ids, new.ids)}
            out.append(self._of_tree(_renamed(self._tree, change), sources))
        return out

    # ---- calculating ----

    def _both(self, other, how):
        if isinstance(other, RandomVariable):
            return self._of_tree(how(self._tree, other._tree), {**self._sources, **other._sources})
        if isinstance(other, (str, _WithUnits, Event)):
            return NotImplemented
        other = _as_expr(other)
        return NotImplemented if other is None else self._of_tree(how(self._tree, other), self._sources)

    def __add__(self, other):
        return self._both(other, lambda a, b: a + b)

    def __radd__(self, other):
        return self._both(other, lambda a, b: b + a)

    def __sub__(self, other):
        return self._both(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._both(other, lambda a, b: b - a)

    def __mul__(self, other):
        return self._both(other, lambda a, b: a * b)

    def __rmul__(self, other):
        return self._both(other, lambda a, b: b * a)

    def __truediv__(self, other):
        return self._both(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._both(other, lambda a, b: b / a)

    def __pow__(self, other):
        return self._both(other, lambda a, b: a ** b)

    def __rpow__(self, other):
        return self._both(other, lambda a, b: b ** a)

    def __neg__(self):
        return self._of_tree(-self._tree, self._sources)

    def __pos__(self):
        return self

    def __abs__(self):
        return self._of_tree(_call("abs", self._tree), self._sources)

    def _function(self, name):
        return self._of_tree(_call(name, self._tree), self._sources)

    # ---- comparing ----

    def _event(self, other, relation, flipped):
        gap = self._both(other, lambda a, b: b - a if flipped else a - b)
        if gap is NotImplemented:
            return gap
        condition = _compared(relation, gap._tree)
        return Event(_changed(condition, _simplify_unless_extreme), gap._sources)

    def __gt__(self, other):
        return self._event(other, ">", False)

    def __ge__(self, other):
        return self._event(other, ">=", False)

    def __lt__(self, other):
        return self._event(other, ">", True)

    def __le__(self, other):
        return self._event(other, ">=", True)

    def __eq__(self, other):
        return self._event(other, "==", False)

    def __ne__(self, other):
        return self._event(other, "!=", False)

    __hash__ = object.__hash__

    def __bool__(self):
        raise TypeError("a random variable isn't true or false")

    # ---- what it is ----

    def _law_of_source(self):
        return next(iter(self._sources.values())).law

    def _law(self):
        """A law for the whole formula, or None if there is no simple one."""
        if not hasattr(self, "_found"):
            with _more_digits():
                self._found = _simple_law(self._tree, self._sources)
        return self._found

    def is_discrete(self):
        """Are its values separate numbers, with a chance for each? Else it is continuous, at least in part."""
        return all(self._sources[v].discrete for v in _ids(self._tree))

    def __repr__(self):
        law = self._law()
        if law is not None:
            return f"<random variable: {law!r}>"
        parts = []
        for v in sorted(_ids(self._tree)):
            text = repr(self._sources[v].law) if self._sources[v].law else "a joint distribution"
            if text not in parts:
                parts.append(text)
        if not parts:
            return f"<random variable: always {_evaluate(self._tree, {}, {})}>"
        return f"<random variable, made from {', '.join(parts[:4])}{' and more' if len(parts) > 4 else ''}>"

    # ---- chances ----

    def chances(self):
        """All values with their chances, as a dict. The variable must have finitely many values."""
        with _more_digits():
            found = _table_of([self._tree], self._sources)
        return {x: found[x,] + 0 for x, in sorted(found)}

    def pmf(self, x):
        """The chance to be exactly x."""
        law = self._law()
        if law is not None and law.lattice:
            return _worked_out(lambda: (law.pdf(Num(x)), law.exact))
        return probability(self == Num(x))

    def pdf(self, x):
        """The density at x. A ValueError if there is none, because the values are separate numbers."""
        x = Num(x)
        if self.is_discrete():
            raise ValueError("this variable has separate values, so it has no density. Use pmf")
        law = self._law()
        if law is not None:
            return _worked_out(lambda: (law.pdf(x), law.exact))
        return _worked_out(lambda: _density(self._tree, x, True, self._sources))

    def cdf(self, x, upper=False):
        """The chance to be at most x, or above x if upper is True."""
        return probability(self > Num(x) if upper else self <= Num(x))

    def quantile(self, p, upper=False):
        """The x that it stays at or below with chance p. If upper is True, p is the chance to be above it."""
        def work():
            law = self._law()
            if law is not None and not isinstance(law, L._Lattice):
                return law.quantile(Num(p), upper), law.exact
            if self.is_discrete():
                return self._table_law().quantile(Num(p), upper), True
            below, above = L.D._both_tails(p, upper)
            found = self._monotone(below, above)
            if found is not None:
                return found, True
            old, Num.precision = Num.precision, _NUMERIC
            try:
                shell = _Shell(self._tree, self._sources)
                return L._quantile_by_search(shell, above if above < below else below, above < below, digits=13), False
            finally:
                Num.precision = old
        return _worked_out(work)

    def _table_law(self):
        tables = {id(s): s for s in self._sources.values()}
        if any(s.law is not None and not s.law.table and not isinstance(s.law, L.Binomial) for s in tables.values()):
            found = _table_of([self._tree], self._sources, True)
        else:
            found = _table_of([self._tree], self._sources)
        return L.Table({x: p for (x,), p in found.items()})

    def _monotone(self, below, above):
        """The quantile of a function that only goes up or only goes down, or None."""
        (tree,), sources = _merged([self._tree], self._sources)
        ids = _ids(tree)
        if len(ids) != 1 or not below or not above:
            return None
        var, = ids
        law = sources[var].law
        if law is None or law.lattice or not law.exact:
            return None

        def at(q, up):
            return _evaluate(tree, {var: law.quantile(q, up)}, {})
        try:
            places = [at(Num(k) / 40, False) for k in range(1, 40)]
        except (ValueError, ZeroDivisionError):
            return None
        rising = all(a < b for a, b in zip(places, places[1:]))
        if not rising and not all(a > b for a, b in zip(places, places[1:])):
            return None
        small, up = min(below, above), (above < below) == rising
        x = at(small, up)
        p, _ = _chance((">", _simplify(tree - x if above < below else x - tree)), sources)
        return x if abs(p - small) <= small * Num(10) ** (15 - Num.precision) else None

    def median(self):
        """The middle: as likely to be above as below."""
        return self.quantile("0.5")

    def interval(self, level="0.95"):
        """From where to where it is with this chance, with the same chance on both sides: a pair."""
        level = Num(level)
        if not 0 < level < 1:
            raise ValueError("level must be between 0 and 1")
        rest = (1 - level) / 2
        return self.quantile(rest), self.quantile(rest, upper=True)

    def support(self):
        """The lowest and the highest value it can have, as a pair. They can be -inf and inf."""
        law = self._law()
        if law is not None:
            return _shown_end(law.low, -1), _shown_end(law.high, 1)
        with _more_digits():
            tree = _simplify(self._tree)
            if any(_count_of(tree, v) > 1 for v in _ids(tree)):
                if self.is_discrete():
                    values = list(self._table_law().chances)
                    return values[0] + 0, values[-1] + 0
                raise ValueError("ashmath doesn't know the support of this mix. quantile(0.001) gives an idea")
            low, high = _range(tree, self._sources)
        return _shown_end(low if low is None else low + 0, -1), _shown_end(high if high is None else high + 0, 1)

    # ---- moments ----

    def mean(self):
        """The mean, or expected value. An ArithmeticError if there is none, as for a Cauchy variable."""
        return _worked_out(_mean, self._tree, self._sources)

    def _central(self, n):
        """(the mean of (X - mean)**n, whether all digits are right)."""
        mean, exact = _mean(self._tree, self._sources)
        tree = self._tree - mean
        if self._tree.op == "of":                  # the largest of a and b minus m is that of a - m and b - m
            tree = Expr("of", self._tree.args[0], *[_simplify(a - mean) for a in self._tree.args[1:]])
        value, sure = _mean(tree ** n, self._sources)
        if exact and sure or self._tree.op == "of":
            return value, exact and sure
        spread = value if n == 2 else self._variance()[0]
        if spread * 100 > mean ** 2:
            return value, False
        # multiplied out, integrals would lose digits to each other
        return _Run(True, (_simplify(self._tree - mean)) ** n, self._sources).result()

    def variance(self):
        """The mean of (X - mean)**2."""
        return _worked_out(self._variance)

    def _variance(self):
        total, exact = Num(0), True
        for tree in _independent_parts(self._tree, self._sources):
            value, sure = self._of_tree(tree, self._sources)._central(2)
            total, exact = total + value, exact and sure
        return total, exact

    def standard_deviation(self):
        """The square root of the variance."""
        def work():
            value, exact = self._variance()
            return sqrt(value), exact
        return _worked_out(work)

    def moment(self, n, center=0):
        """The mean of (X - center)**n. For moments around the mean, use center=X.mean()."""
        n = _whole_number(n, "n")
        if n < 0:
            raise ValueError("n must be 0 or more")
        return _worked_out(_mean, (self._tree - _as_expr(center)) ** n, self._sources)

    def skewness(self):
        """How much it leans to one side: the mean of ((X - mean)/sd)**3."""
        return self._standardized(3)

    def kurtosis(self):
        """How heavy the tails are: the mean of ((X - mean)/sd)**4, minus the 3 that a normal variable has."""
        return self._standardized(4)

    def _standardized(self, n):
        def work():
            value, exact = self._central(n)
            variance, sure = self._variance()
            if not variance:
                raise ValueError("this is always the same number")
            return value / sqrt(variance) ** n - (3 if n == 4 else 0), exact and sure
        return _worked_out(work)

    def cumulant(self, n):
        """Cumulant number n. The first three are the mean, the variance and the third central moment, and those of
        a sum of independent variables add up."""
        n = _whole_number(n, "n")
        if n < 1:
            raise ValueError("n must be 1 or more")

        def work():
            found = [_mean(self._tree ** k, self._sources) for k in range(1, n + 1)]
            moments, known = [Num(1)] + [m for m, _ in found], []
            for k in range(1, n + 1):
                known.append(moments[k] - sum((_choose(k - 1, j - 1) * known[j - 1] * moments[k - j]
                                               for j in range(1, k)), Num(0)))
            return known[-1], all(sure for _, sure in found)
        return _worked_out(work)

    def covariance(self, other):
        """The mean of (X - its mean)(Y - its mean). It is 0 if they are independent."""
        return _worked_out(_covariance, self, _as_variable(other))

    def correlation(self, other):
        """The covariance over both standard deviations, from -1 to 1."""
        def work():
            both, exact = _covariance(self, other)
            (v, sure), (w, certain) = self._variance(), other._variance()
            if not v or not w:
                raise ValueError("a variable that is always the same has no correlation")
            return both / sqrt(v * w), exact and sure and certain
        other = _as_variable(other)
        return _worked_out(work)

    def entropy(self):
        """The entropy in nats: the mean of -ln of the chance, or of the density."""
        if self.is_discrete():
            with _more_digits():
                value = -sum((p * ln(p) for p in self._table_law().chances.values()), Num(0))
            return value + 0
        law = self._law()
        if law is None:
            law = _Shell(self._tree, self._sources)
        if isinstance(law, L.Normal):
            with _more_digits():
                value = (1 + ln(2 * Num.pi() * law.sd ** 2)) / 2
            return value + 0

        def f(x):
            p = law.pdf(x)
            return -p * ln(p) if p else Num(0)
        value = _numeric(lambda: L._integrated(f, law.low, law.high, law.marks(), 10))
        return _round_to(value, abs(value) or Num(1), 9)

    def _formula_or(self, name, formula, number):
        """A generating function as a formula if every part has one, else as a function that adds up."""
        with _more_digits():
            (tree,), sources = _merged([self._tree], self._sources)
            linear, other = _linear_parts(tree)
            laws = {v: sources[v].law for v in linear}
            if not other and all(law is not None and getattr(law, name) is not None
                                 and not (law.table and len(law.chances) > 40) for law in laws.values()):
                shift = _evaluate(tree, {v: Num(0) for v in linear}, {})
                found = _simplify(formula(laws, linear, shift))
                return (_Formula if name == "pgf" else _Generating)(found, ("z",) if name == "pgf" else ("t",), number)
        return number

    def moment_generating_function(self):
        """The function M(t) = mean of e**(t X), as a formula if there is one. Its n-th derivative at 0 is the mean of
        X**n, and for a sum of independent variables these functions are multiplied. If the mean is infinite for some
        t, those values raise an ArithmeticError."""
        def value(t):
            t = Num(t)
            return _worked_out(_mean, _call("exp", t * self._tree), self._sources) if t else Num(1)

        def formula(laws, linear, shift):
            t = Expr("x", 0)
            out = _call("exp", shift * t) if shift else _as_expr(1)
            for v, c in linear.items():
                out = out * laws[v].mgf(c * t)
            return out
        return self._formula_or("mgf", formula, value)

    def characteristic_function(self):
        """The function mean of e**(i t X), as a formula if there is one. Unlike the moment generating function it
        always exists."""
        def value(t):
            t = Num(t)
            if not t:
                return Num(1)
            parts = [_worked_out(_mean, _call(name, t * self._tree), self._sources) for name in ("cos", "sin")]
            return parts[0] + I * parts[1]

        def formula(laws, linear, shift):
            t = _as_expr(I) * Expr("x", 0)
            out = _call("exp", shift * t) if shift else _as_expr(1)
            for v, c in linear.items():
                out = out * laws[v].mgf(_simplify(c * t))
            return out
        law = self._law()
        if isinstance(law, L.Cauchy):
            t = Expr("x", 0)
            return _Formula(_simplify(_call("exp", _as_expr(I * law.center) * t - law.scale * _call("abs", t))), ("t",))
        return self._formula_or("mgf", formula, value)

    def probability_generating_function(self):
        """For counts: the function mean of z**X, as a formula if there is one. The factor of z**k in it is the
        chance of k."""
        if not self.is_discrete():
            raise ValueError("this is only for variables whose values are 0, 1, 2 and so on")

        def value(z):
            return _worked_out(lambda: (sum((p * Num(z) ** x for x, p in self._table_law().chances.items()), Num(0)), True))

        def formula(laws, linear, shift):
            z = Expr("x", 0)
            out = z ** _as_expr(shift)
            for v, c in linear.items():
                out = out * laws[v].pgf(z ** _as_expr(c))
            return out
        return self._formula_or("pgf", formula, value)

    # ---- the rest ----

    def given(self, event):
        """The variable when you know that an event happened, such as X.given(X > 2), as a new random variable that is
        independent of everything else. The event can also be an equation about a continuous one, like
        X.given(X + Y == 1)."""
        sources, condition = {**self._sources, **event._sources}, event._condition
        if all(sources[v].discrete for v in _ids(self._tree) | _event_ids(condition)):
            with _more_digits():
                found = _table_of([self._tree], sources, True, condition)
                total = sum(found.values(), Num(0))
                if not total:
                    raise ValueError("this event has the chance 0")
                return self._of_law(L.Table({x: p / total for (x,), p in found.items()}))
        return self._of_law(_numeric(lambda: _Given(self._tree, sources, condition)))

    def is_independent(self, other):
        """Is it independent of another random variable? For continuous ones that are made from the same parts, this
        needs normal variables."""
        if not _shared_sources(self, other):
            return True
        sources = {**self._sources, **other._sources}
        if self.is_discrete() and other.is_discrete():
            with _more_digits():
                both = _table_of([self._tree, other._tree], sources, True)
                first, second = {}, {}
                for (x, y), p in both.items():
                    first[x], second[y] = first.get(x, Num(0)) + p, second.get(y, Num(0)) + p
                room = Num(10) ** (20 - Num.precision)
                return all(abs(both.get((x, y), Num(0)) - p * q) <= room for x, p in first.items() for y, q in second.items())
        parts = [_linear_parts(tree) for tree in (self._tree, other._tree)]
        if any(rest for _, rest in parts) or not all(isinstance(sources[v].law, L.Normal) for linear, _ in parts for v in linear):
            if abs(self.covariance(other)) > Num("1e-9"):
                return False
            raise ValueError("ashmath can't decide this. Compare the chances of events with Event.is_independent")
        return abs(self.covariance(other)) <= Num(10) ** (10 - Num.precision)

    def sample(self, count):
        """A list of random values. set_seed(1) makes them the same every time."""
        return [row[0] for row in _samples([self._tree], self._sources, count)]


for _name in ("sqrt", "exp", "ln", "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos", "atan", "asinh", "acosh", "atanh"):
    def _made(self, _name=_name):
        return self._function(_name)
    _made.__name__, _made.__doc__ = _name, f"{_name}(X), as a random variable. You can also write {_name}(X)."
    _made.__qualname__ = f"RandomVariable.{_name}"
    setattr(RandomVariable, _name, _made)
del _name, _made


class _Generating(_Formula):
    """A generating function, which is 1 at 0. Its formula can be 0/0 there."""

    def __call__(self, t):
        if not isinstance(t, (Expr, _WithUnits)) and not hasattr(t, "slope") and Num(t) == 0:
            return Num(1)
        return super().__call__(t)


class _Shell(L._Law):
    """The law of a formula, whose values are worked out one by one."""

    exact = False

    def __init__(self, tree, sources):
        self.tree, self.sources = tree, sources
        self.low, self.high = _range(_simplify_unless_extreme(tree), sources)

    def cdf(self, x, upper=False):
        condition = _compared(">=" if not upper else ">", _simplify_unless_extreme(self.tree - x if upper else x - self.tree))
        return _chance(condition, self.sources)[0]

    def pdf(self, x):
        return _density(self.tree, x, True, self.sources)[0]

    def quantile(self, p, upper=False):
        return L._quantile_by_search(self, p, upper, digits=10)


class _Given(L._Law):
    """The law of a formula when you know that an event happened."""

    exact, name = False, "conditional"

    def __init__(self, tree, sources, condition):
        self.tree, self.sources = tree, sources
        self.condition, self.at = _equation(condition, sources)
        if self.at is not None and not _ids(self.at) & _ids(tree) and self.condition is True:
            self.at = None
        self.total = self._run(True, None)
        if not self.total > 0:
            raise ValueError("this event has the chance 0")
        self.known, self.moments = {}, {}
        # for a condition on the variable itself, its ends
        if _ids(tree) and self.at is None and tree.op == "x":
            law = sources[tree.args[0]].law_of(tree.args[0])
            if _event_ids(self.condition) <= {tree.args[0]} and self.condition is not True:
                cells = _Run(True, None, sources)._cells(self.condition, tree.args[0], law)
                self.low, self.high = cells[0][0], cells[-1][1]
            else:
                self.low, self.high = law.low, law.high

    def __repr__(self):
        return "conditional distribution"

    def _run(self, condition, value):
        return _Run(_joined("and", [self.condition, condition]), value, self.sources, self.at).result()[0]

    def cdf(self, x, upper=False):
        if (x, upper) not in self.known:
            gap = _simplify(self.tree - x if upper else x - self.tree)
            self.known[x, upper] = self._run((">" if upper else ">=", gap) if _ids(gap) else True, None) / self.total
        return self.known[x, upper]

    def pdf(self, x):
        if self.at is None:
            return _density(self.tree, x, self.condition, self.sources)[0] / self.total
        step = max(abs(x), Num(1)) * Num("1e-3")            # from the cdf, with the error of order 8
        weights = ((1, Num(4) / 5), (2, -Num(1) / 5), (3, Num(4) / 105), (4, -Num(1) / 280))
        return max(sum((w * (self.cdf(x + k * step) - self.cdf(x - k * step)) for k, w in weights), Num(0)) / step, Num(0))

    def power(self, r):
        if r not in self.moments:
            self.moments[r] = self._run(True, self.tree ** _as_expr(r)) / self.total
        return self.moments[r]

    def quantile(self, p, upper=False):
        return L._quantile_by_search(self, p, upper, digits=11)

    def draw(self, n):
        if self.at is None and self.total > Num("0.001"):       # try until the event happens
            out = []
            while len(out) < n:
                rows = _samples([self.tree], self.sources, max(20, int((n - len(out)) / self.total) + 1), self.condition)
                out += [x for x, in rows]
            return out[:n]
        return [self.quantile(u) for u in L.S.uniform_sample(n)]


def _numeric(f):
    """f() with the digits that integrals work with."""
    old, Num.precision = Num.precision, _NUMERIC
    try:
        return f()
    finally:
        Num.precision = old


def _again(source):
    """A new source with the same distribution."""
    if source.law is not None:
        return _Source(source.law)
    if source.rows is not None:
        return _Source(rows=source.rows)
    new = type(source)(f=source.f, ranges=[(r.low, r.high, r.marks()) for r in source.ranges])
    new.region = _changed(source.region, lambda t: _renamed(t, {a: Expr("x", b) for a, b in zip(source.ids, new.ids)}))
    return new


def _renamed(tree, change):
    if tree.op == "x":
        return change[tree.args[0]]
    return Expr(tree.op, *[_renamed(a, change) if isinstance(a, Expr) else a for a in tree.args])


def _as_variable(x):
    return x if isinstance(x, RandomVariable) else RandomVariable({Num(x): 1})


def _independent_parts(tree, sources):
    """The terms of a sum, together where they share something random. Constants are left out."""
    parts, waiting = [], [(1, tree)]
    while waiting:
        sign, t = waiting.pop()
        if t.op in ("+", "-"):
            waiting += [(sign, t.args[0]), (sign if t.op == "+" else -sign, t.args[1])]
        elif t.op == "neg":
            waiting.append((-sign, t.args[0]))
        elif _ids(t):
            parts.append(t if sign > 0 else -t)
    out = []
    for places in _groups([_ids(t) for t in parts], sources):
        total = parts[places[0]]
        for k in places[1:]:
            total = total + parts[k]
        out.append(total)
    return out


def _covariance(X, Y):
    sources = {**X._sources, **Y._sources}
    if not _shared_sources(X, Y):
        return Num(0), True
    (a, sure), (b, certain) = _mean(X._tree, X._sources), _mean(Y._tree, Y._sources)
    value, exact = _mean((X._tree - a) * (Y._tree - b), sources)
    if exact and sure and certain:
        return value, True
    return _Run(True, _simplify(X._tree - a) * _simplify(Y._tree - b), sources).result()


def _table_of(trees, sources, cut=False, condition=True):
    """{values of the formulas: chance} for discrete sources. With cut, counts without an end stop where nothing is
    left in Num.precision digits."""
    if condition is True and len(trees) == 1:
        trees, sources = _merged(trees, sources)
    used = frozenset().union(*[_ids(t) for t in trees]) | _event_ids(condition)
    sources = _only(sources, used)
    different = list({id(s): s for s in sources.values()}.values())
    if not all(s.discrete for s in different):
        raise ValueError("a continuous variable has no table of chances")
    if not cut and any(s.law is not None and s.law.high is None for s in different):
        raise ValueError("this variable has infinitely many values. pmf gives the chance of each")
    size = 1
    for s in different:
        size *= len(s.rows) if s.rows is not None else len(s.law.values())
    if size > _ENOUGH:
        raise ValueError(f"this has {size} combinations of values, which is too many. Use X.sample(n) to estimate it")
    found = {}
    old = Num.precision
    for env, p in _with_values(different):
        if _true(condition, env):
            key = tuple(_evaluate(t, env, {}) for t in trees)
            Num.precision = old - 8                 # so that 1/3 + 2/3 and 1 are the same value
            key = tuple(x + 0 for x in key)
            Num.precision = old
            found[key] = found.get(key, Num(0)) + p
    return found


def _samples(trees, sources, count, condition=True):
    """Rows with values of these formulas together. Where the condition doesn't hold, there is no row."""
    count = _whole_number(count, "count")
    if count < 0:
        raise ValueError("count must be 0 or more")
    used = _only(sources, frozenset().union(*[_ids(t) for t in trees]) | _event_ids(condition))
    different = list({id(s): s for s in used.values()}.values())
    columns = {}
    for s in different:
        if s.law is not None:
            columns[s.ids[0]] = s.law.draw(count)
        else:
            rows = s.draw(count)
            columns.update({v: [row[k] for row in rows] for k, v in enumerate(s.ids)})
    out = []
    for k in range(count):
        env = {v: column[k] for v, column in columns.items()}
        if _true(condition, env):
            out.append([_evaluate(t, env, {}) for t in trees])
    return out


def _equation(condition, sources):
    """An event as (the rest, a formula that must be 0). The formula is None unless the event is or has an equation
    about something continuous, which has the chance 0 but can still be known."""
    parts = list(condition[1:]) if not isinstance(condition, bool) and condition[0] == "and" else [condition]
    at = None
    for p in list(parts):
        if not isinstance(p, bool) and p[0] == "==" and any(not sources[v].discrete for v in _ids(p[1])):
            if at is not None:
                raise ValueError("only one equation about continuous variables can be known at the same time")
            at = p[1]
            parts.remove(p)
    return _joined("and", parts), at


def _known(event):
    if isinstance(event, bool):
        return Event(event, {})
    if not isinstance(event, Event):
        raise TypeError("this needs an event, such as X > 3")
    return event


def probability(event, given=None):
    """The chance of an event, also when you know that another one happened.

    Parameters
    ----------
    event : Event
        What can happen, such as ``X + Y > 3``.
    given : Event, optional
        What you know. It can also be an equation about a continuous variable, like ``X == 2``.

    Returns
    -------
    Num
        A chance from 0 to 1.

    Raises
    ------
    ValueError
        If what is given can't happen, or too many variables are mixed.

    See Also
    --------
    expectation : The mean, also given an event.
    bayes : Turns the chances around, from a few numbers.
    RandomVariable.given : A variable when you know an event.

    Notes
    -----
    The chance of A given B is P(A and B)/P(B). An equation such as ``X == 2`` for a continuous X has the chance
    0, and then this is the limit for X closer and closer to 2.

    Examples
    --------
    >>> X, Y = RandomVariable.die(), RandomVariable.die()
    >>> probability((X == 6) | (Y == 6))
    Num('0.30555555555555555555555555555555555555555555555556')
    >>> probability(X == 6, given=X + Y >= 11)
    Num('0.66666666666666666666666666666666666666666666666667')

    The exponential distribution doesn't remember how long you waited:

    >>> T = RandomVariable.exponential(10)
    >>> probability(T > 15, given=T > 5) == probability(T > 10)
    True

    A point in a square that is also in a circle:

    >>> U, V = RandomVariable.uniform(-1, 1), RandomVariable.uniform(-1, 1)
    >>> probability(U**2 + V**2 < 1), pi()/4
    (Num('0.785398163397'), Num('0.78539816339744830961566084581987572104929234984378'))

    When a sum of two is known:

    >>> A, B = RandomVariable.exponential(), RandomVariable.exponential()
    >>> probability(A > 1, given=A + B == 4)
    Num('0.75')
    """
    event = _known(event)
    if given is None:
        return _worked_out(_chance, event._condition, event._sources)
    given = _known(given)
    sources = {**event._sources, **given._sources}
    condition, at = _equation(given._condition, sources)

    def work():
        if at is None:
            below, sure = _chance(condition, sources)
            above, exact = _chance(_joined("and", [event._condition, condition]), sources)
        else:
            below, sure = _Run(condition, None, sources, at).result()
            above, exact = _Run(_joined("and", [event._condition, condition]), None, sources, at).result()
        if not below:
            raise ValueError("what is given has the chance 0")
        return above / below, exact and sure
    return _worked_out(work)


def expectation(X, given=None):
    """The mean of a random variable, also when you know that an event happened.

    Parameters
    ----------
    X : RandomVariable
        The variable, or anything calculated from some, like ``X*Y``.
    given : Event, optional
        What you know. It can also be an equation about a continuous variable, like ``X + Y == 2``.

    Returns
    -------
    Num
        The mean.

    Raises
    ------
    ArithmeticError
        If the mean is infinite or there is none.
    ValueError
        If what is given can't happen, or too many variables are mixed.

    See Also
    --------
    probability : The chance of an event.
    RandomVariable.mean : The same without an event.
    mean : The mean of a list of numbers.

    Examples
    --------
    >>> X, Y = RandomVariable.die(), RandomVariable.die()
    >>> expectation(X), expectation(X, given=X + Y >= 11)
    (Num('3.5'), Num('5.6666666666666666666666666666666666666666666666667'))

    The best guess of a signal when you only see it with noise:

    >>> signal, noise = RandomVariable.normal(0, 2), RandomVariable.normal(0, 1)
    >>> expectation(signal, given=signal + noise == 5)
    Num('4')
    """
    X = _as_variable(X)
    if given is None:
        return X.mean()
    given = _known(given)
    sources = {**X._sources, **given._sources}
    condition, at = _equation(given._condition, sources)

    def work():
        run = _Run(condition, None, sources, at) if at is not None else None
        below, sure = run.result() if run else _chance(condition, sources)
        if not below:
            raise ValueError("what is given has the chance 0")
        above, exact = _Run(condition, X._tree, sources, at).result()
        return above / below, exact and sure
    return _worked_out(work)


def _extreme(name, values, pick):
    if len(values) == 1 and isinstance(values[0], (list, tuple)):
        values = values[0]
    if not values:
        raise ValueError(f"{name} needs at least one value")
    if not any(isinstance(v, RandomVariable) for v in values):
        return pick(Num(v) for v in values)
    if len(values) == 1:
        return values[0]
    values, sources = [_as_variable(v) if not isinstance(v, RandomVariable) else v for v in values], {}
    for v in values:
        sources.update(v._sources)
    return RandomVariable._of_tree(Expr("of", name, *[v._tree for v in values]), sources)


def largest(*values):
    """The largest of some random variables, as a random variable.

    Parameters
    ----------
    *values : RandomVariable or number
        The variables, one by one or in a list.

    Returns
    -------
    RandomVariable or Num
        The largest. For numbers only, a number.

    Raises
    ------
    ValueError
        If there are none.

    See Also
    --------
    smallest : The opposite.
    RandomVariable.copies : Several independent ones with the same distribution.

    Notes
    -----
    Python's own max can't do this, because it needs to know now which one is larger.

    Examples
    --------
    The best of three dice, and the last of five to arrive:

    >>> largest(RandomVariable.die().copies(3)).mean()
    Num('4.9583333333333333333333333333333333333333333333333')
    >>> last = largest(RandomVariable.uniform(0, 60).copies(5))
    >>> last.mean(), probability(last < 30)
    (Num('50'), Num('0.03125'))
    """
    return _extreme("largest", values, max)


def smallest(*values):
    """The smallest of some random variables, as a random variable.

    Parameters
    ----------
    *values : RandomVariable or number
        The variables, one by one or in a list.

    Returns
    -------
    RandomVariable or Num
        The smallest. For numbers only, a number.

    Raises
    ------
    ValueError
        If there are none.

    See Also
    --------
    largest : The opposite.

    Examples
    --------
    How long until the first of three lamps breaks, if each lasts 6 years on average:

    >>> first = smallest(RandomVariable.exponential(6).copies(3))
    >>> first.mean(), first.pdf(0)
    (Num('2'), Num('0.5'))
    """
    return _extreme("smallest", values, min)
