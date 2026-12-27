"""Several random variables that depend on each other."""

from ..calculus.series import inf
from ..core.expressions import _CantWrite, _Condition, _simplify
from ..core.functions import exp, ln, sqrt
from ..core.matrix import det, inverse, Matrix
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.state import _comparing, _tracing
from ..core.vector import Vector
from ..number_theory.combinatorics import binomial as _choose
from ..statistics.samples import uniform_sample
from .engine import _joined, _NUMERIC, _opposite, _Run, _Source, _true
from .formulas import _ids
from .random_variables import (
    _as_variable, _end, _more_digits, _samples, _SHOWN, _short_number, _table_of, probability, RandomVariable)

__all__ = ["JointDistribution"]


class JointDistribution:
    """Random variables that belong together, with the chances of all combinations.

    Parameters
    ----------
    chances : dict, function or RandomVariable
        For separate values, ``{(x, y): chance}``. For continuous variables, their density: a function of as many
        numbers, which is divided by its total. Or the random variables themselves, one by one.
    on : list of tuple, optional
        For a density, from where to where each variable lives, such as [(0, 1), (0, inf)].
    where : function, optional
        For a density, a condition that the values always meet, such as ``lambda x, y: x + y < 1``. Join
        inequalities with ``&`` and ``|``, with brackets around each.
    breaks : list of list, optional
        For a density, for each variable the numbers where it jumps or has a corner or a narrow peak.

    Raises
    ------
    ValueError
        If a chance is below 0, they don't add up to 1, or on doesn't fit the density.

    See Also
    --------
    RandomVariable : One variable.
    correlation : For two lists of data.

    Notes
    -----
    ``X, Y = J`` gives the variables, and J[0] is the first. What you calculate from them knows how they depend on
    each other. The distribution of one of them alone is called marginal.

    JointDistribution.normal(means, covariances) has the normal distribution in several variables, and
    JointDistribution.multinomial(n, chances) counts how often each of several things happens in n tries.

    Examples
    --------
    >>> J = JointDistribution({("0", "0"): "0.4", (0, 1): "0.1", (1, 0): "0.2", (1, 1): "0.3"})
    >>> rain, wind = J
    >>> rain.mean(), probability(rain == 1, given=wind == 1)
    (Num('0.5'), Num('0.75'))
    >>> J.is_independent(), round(J.mutual_information(), 6)
    (False, Num('0.086305'))

    Two test scores that go up together:

    >>> J = JointDistribution.normal([70, 60], [[100, 60], [60, 100]])
    >>> math, physics = J
    >>> math + physics, math.correlation(physics)
    (<random variable: normal(130, 17.8885)>, Num('0.6'))
    >>> J.when({0: 90})[0]
    <random variable: normal(72, 8)>

    A density on a square:

    >>> X, Y = JointDistribution(lambda x, y: x + y, on=[(0, 1), (0, 1)])
    >>> X.pdf(0.5), X.covariance(Y)
    (Num('1'), Num('-0.00694444444444'))

    A random point in a triangle:

    >>> X, Y = JointDistribution(lambda x, y: 1, on=[(0, 1), (0, 1)], where=lambda x, y: x + y < 1)
    >>> X.mean(), probability(X > 2*Y)
    (Num('0.333333333333'), Num('0.333333333333'))
    """

    def __init__(self, chances, *others, on=None, where=None, breaks=None):
        self._normal = None
        if isinstance(chances, RandomVariable) or others:
            self.variables = tuple(_as_variable(v) for v in (chances, *others))
            return
        if isinstance(chances, (list, tuple)):
            self.variables = tuple(_as_variable(v) for v in chances)
            if not self.variables:
                raise ValueError("a joint distribution needs variables")
            return
        if isinstance(chances, dict):
            rows = {}
            for key, p in chances.items():
                key, p = tuple(Num(x) for x in key), Num(p)
                if not p.is_real() or p < 0:
                    raise ValueError("chances must be 0 or more")
                rows[key] = rows.get(key, Num(0)) + p
            total = sum(rows.values(), Num(0))
            if not rows or len({len(key) for key in rows}) != 1:
                raise ValueError("every combination must have the same number of values")
            if abs(total - 1) > Num("1e-9"):
                raise ValueError(f"the chances add up to {_short_number(total)}, not to 1")
            source = _Source(rows=[(key, p / total) for key, p in rows.items() if p])
        elif callable(chances):
            source = _density_source(chances, on, where, breaks)
        else:
            raise TypeError("give a dict of combinations and their chances, a density, or random variables")
        self.variables = tuple(RandomVariable._of_tree(t, {k: source for k in source.ids}) for t in source.trees())

    @classmethod
    def normal(cls, means, covariances):
        """The normal distribution in several variables. The Matrix of covariances must be symmetric and positive
        definite, and has the variances on its diagonal."""
        from ..linear_algebra.decompositions import cholesky
        means, C = [Num(m) for m in means], Matrix(covariances)
        n = len(means)
        if C.shape != (n, n):
            raise ValueError(f"{n} means need a {n} x {n} matrix of covariances")
        if not all(c.is_real() for row in C.entries for c in row) or not C.is_symmetric() or not C.is_positive_definite():
            raise ValueError("the matrix of covariances must be symmetric and positive definite")
        with _more_digits():
            root = cholesky(C)
        parts = [RandomVariable.normal() for _ in range(n)]
        J = cls([m + sum((root[i, k] * parts[k] for k in range(1, i + 1)), root[i, 0] * parts[0]) for i, m in enumerate(means)])
        J._normal = Vector(means), C
        return J

    @classmethod
    def multinomial(cls, n, chances):
        """How often each of several things happens in n independent tries, if you know the chance of each."""
        n, chances = _whole_number(n, "n"), [Num(p) for p in chances]
        if n < 0 or not chances or any(p < 0 for p in chances) or abs(sum(chances) - 1) > Num("1e-9"):
            raise ValueError("multinomial needs n of 0 or more, and chances that add up to 1")
        if _choose(n + len(chances) - 1, n) > 200000:
            raise ValueError("this has too many combinations")
        rows = {}

        def fill(left, k, key, p):
            if k == len(chances) - 1:
                rows[key + (left,)] = p * chances[k] ** left
                return
            for count in range(left + 1):
                fill(left - count, k + 1, key + (count,), p * _choose(left, count) * chances[k] ** count)
        with _more_digits():
            fill(n, 0, (), Num(1))
            return cls(rows)

    def __iter__(self):
        return iter(self.variables)

    def __len__(self):
        return len(self.variables)

    def __getitem__(self, k):
        return self.variables[k]

    def __repr__(self):
        return f"<joint distribution of {len(self)} variables>"

    def _all(self):
        return [v._tree for v in self.variables], {k: s for v in self.variables for k, s in v._sources.items()}

    def is_discrete(self):
        """Are the values of all variables separate numbers?"""
        return all(v.is_discrete() for v in self.variables)

    # ---- chances ----

    def chances(self):
        """All combinations of values with their chances, as a dict. There must be finitely many."""
        with _more_digits():
            found = _table_of(*self._all())
        return {key: found[key] + 0 for key in sorted(found)}

    def pmf(self, *values):
        """The chance of exactly these values."""
        return probability(self._event([v == Num(x) for v, x in zip(self.variables, self._given(values))]))

    def cdf(self, *values):
        """The chance that each variable is at most its value."""
        return probability(self._event([v <= Num(x) for v, x in zip(self.variables, self._given(values))]))

    def _given(self, values):
        if len(values) != len(self):
            raise ValueError(f"this needs {len(self)} values")
        return values

    @staticmethod
    def _event(events):
        both = events[0]
        for e in events[1:]:
            both = both & e
        return both

    def pdf(self, *values):
        """The density at these values. It is known for a density that you gave, for normal variables, and for
        independent ones."""
        values = [Num(x) for x in self._given(values)]
        if self._normal:
            with _more_digits():
                mean, C = self._normal
                gap = Vector(values) - mean
                value = exp(-gap.dot(inverse(C) @ gap) / 2) / sqrt((2 * Num.pi()) ** len(self) * det(C))
            return value + 0
        trees, sources = self._all()
        first = sources[next(iter(_ids(trees[0])))] if _ids(trees[0]) else None
        if first is not None and first.f and [t.key for t in trees] == [t.key for t in first.trees()]:
            inside = all((r.low is None or x >= r.low) and (r.high is None or x <= r.high)
                         for r, x in zip(first.ranges, values)) and _true(first.region, dict(zip(first.ids, values)))
            value = first.f(*values) if inside else Num(0)
            return _round_to(value, abs(value), _SHOWN)
        if self._separate():
            value = Num(1)
            for v, x in zip(self.variables, values):
                value *= v.pdf(x)
            return value
        raise ValueError("ashmath doesn't know the density of these variables together")

    def _separate(self):
        """Are they made from different sources?"""
        seen = set()
        for v in self.variables:
            own = {k for i in _ids(v._tree) for k in v._sources[i].ids}
            if own & seen:
                return False
            seen |= own
        return True

    # ---- moments ----

    def mean(self):
        """The means of all variables, as a Vector."""
        return Vector([v.mean() for v in self.variables])

    def covariance_matrix(self):
        """The Matrix with the covariance of every two variables, and the variances on its diagonal."""
        if self._normal:
            return self._normal[1]
        return self._matrix(lambda a, b: a.variance() if a is b else a.covariance(b))

    def correlation_matrix(self):
        """The Matrix with the correlation of every two variables."""
        return self._matrix(lambda a, b: Num(1) if a is b else a.correlation(b))

    def _matrix(self, f):
        n = len(self)
        found = {(i, j): f(self[i], self[j]) for i in range(n) for j in range(i, n)}
        return Matrix([[found[min(i, j), max(i, j)] for j in range(n)] for i in range(n)])

    def mutual_information(self):
        """How much the variables say about each other, in nats: 0 if they are independent. It is the sum of the
        entropies of each, minus the entropy of all together."""
        if self._normal:
            with _more_digits():
                C = self._normal[1]
                value = -ln(det(C))
                for k in range(len(self)):
                    value += ln(C[k, k])
            return value / 2
        if self._separate():
            return Num(0)
        with _more_digits():
            table = _table_of(*self._all())
            singles = [{} for _ in self.variables]
            for key, p in table.items():
                for single, x in zip(singles, key):
                    single[x] = single.get(x, Num(0)) + p
            total = Num(0)
            for key, p in table.items():
                alone = Num(1)
                for single, x in zip(singles, key):
                    alone *= single[x]
                total += p * ln(p / alone)
            total = Num(0) if abs(total) < Num(10) ** (25 - Num.precision) else total
        return total + 0

    def is_independent(self):
        """Are the variables independent of each other: is every chance the product of the separate ones?"""
        if self._separate():
            return True
        if self._normal:
            return self._normal[1].is_diagonal()
        return self.mutual_information() < Num(10) ** (10 - Num.precision)

    # ---- the rest ----

    def when(self, values):
        """The joint distribution of the other variables when you know some of them: ``J.when({0: 2.5})`` if the
        first one is 2.5. This is for separate values and for normal variables."""
        values = {_whole_number(k, "the place") % len(self): Num(x) for k, x in values.items()}
        rest = [k for k in range(len(self)) if k not in values]
        if not rest or not values:
            raise ValueError("give the values of some of the variables, but not of all")
        if self._normal:
            with _more_digits():
                mean, C = self._normal

                def part(rows, columns):
                    return Matrix([[C[i, j] for j in columns] for i in rows])
                known = sorted(values)
                pull = part(rest, known) @ inverse(part(known, known))
                shift = pull @ Vector([values[k] - mean[k] for k in known])
                means = [mean[k] + s for k, s in zip(rest, shift)]
                left = part(rest, rest) - pull @ part(known, rest)
                left = (left + left.T) / 2
            return JointDistribution.normal([m + 0 for m in means], Matrix([[c + 0 for c in row] for row in left.entries]))
        if not self.is_discrete():
            raise ValueError("this is only for separate values and normal variables. X.given(Y == 2) works for others")
        with _more_digits():
            rows = {}
            for key, p in _table_of(*self._all(), cut=True).items():
                if all(key[k] == x for k, x in values.items()):
                    rest_key = tuple(key[k] for k in rest)
                    rows[rest_key] = rows.get(rest_key, Num(0)) + p
            total = sum(rows.values(), Num(0))
            if not total:
                raise ValueError("these values have the chance 0")
            return JointDistribution({key: p / total for key, p in rows.items()})

    def sample(self, count):
        """A list of random Vectors with a value for each variable."""
        return [Vector(row) for row in _samples(*self._all(), count)]


class _DensitySource(_Source):
    """Continuous variables with a density for all of them."""

    def draw(self, count):
        """Random points: any point of the box, which is kept with a chance that goes with the density."""
        if any(r.low is None or r.high is None for r in self.ranges):
            raise ValueError("ashmath can only sample a joint density if all its ranges are finite")
        old, Num.precision = Num.precision, 20
        try:
            n = max(3, int(round(1600 ** (1 / len(self.ranges)))))
            places = [[r.low + (r.high - r.low) * (k + Num("0.5")) / n for k in range(n)] for r in self.ranges]
            points = [()]
            for axis in places:
                points = [p + (x,) for p in points for x in axis]
            inside = [p for p in points if _true(self.region, dict(zip(self.ids, p)))]
            top = max((self.f(*p) for p in inside), default=Num(1)) * Num("1.2")
            out = []
            while len(out) < count:
                *point, u = [r.low + (r.high - r.low) * v for r, v in zip(self.ranges, uniform_sample(len(self.ranges)))] + \
                    uniform_sample(1)
                if not _true(self.region, dict(zip(self.ids, point))):
                    continue
                height = self.f(*point)
                if height > top:                     # the density is higher than it looked, so start again
                    top, out = height * Num("1.2"), []
                elif u * top < height:
                    out.append(point)
            return out
        finally:
            Num.precision = old


def _density_source(f, on, where, breaks):
    if on is None:
        n = f.__code__.co_argcount if hasattr(f, "__code__") else 0
        if not n:
            raise ValueError("give the ranges of the variables: on=[(0, 1), (0, 1)]")
        on = [(-inf, inf)] * n
    ranges = [(_end(a), _end(b)) for a, b in on]
    if any(a is not None and b is not None and not a < b for a, b in ranges):
        raise ValueError("each range must go from a lower number to a higher one")
    breaks = breaks or [()] * len(ranges)
    if len(breaks) != len(ranges):
        raise ValueError("breaks needs a list for each variable")

    def checked(*x):
        value = Num(f(*x))
        if not value.is_real() or value < 0:
            raise ValueError(f"the density is {value} at {', '.join(map(str, x))}, but it must be 0 or more")
        return value
    parts = [(a, b, sorted(Num(x) for x in marks)) for (a, b), marks in zip(ranges, breaks)]
    raw = _DensitySource(f=checked, ranges=parts)
    if where is not None:
        raw.region = _region(where, raw)
    # the density of all of them, added up
    old, Num.precision = Num.precision, _NUMERIC
    try:
        value = raw.trees()[0] * 0
        for t in raw.trees():
            value = value + t
        total = _Total(value, {k: raw for k in raw.ids}).result()[0]
    except ArithmeticError:
        raise ValueError("this density doesn't add up to a finite number, or it jumps. If it jumps, say where "
                         "with where=lambda x, y: x + y < 1 or with breaks") from None
    finally:
        Num.precision = old
    if not total > 0:
        raise ValueError("a density can't be 0 everywhere")
    raw.f = lambda *x: checked(*x) / total
    return raw


def _region(where, source):
    """A condition on numbers as an event."""
    _tracing[0] += 1
    _comparing[0] += 1
    try:
        found = where(*source.trees())
    except _CantWrite:
        raise ValueError("where must be made of inequalities, joined with & and | and with brackets around each") from None
    finally:
        _tracing[0] -= 1
        _comparing[0] -= 1

    def event(c):
        if not isinstance(c, _Condition):
            raise ValueError("where must give an inequality")
        op, *parts = c.parts
        if op == "~":
            return _opposite(event(parts[0]))
        if op in "&|":
            return _joined("and" if op == "&" else "or", [event(p) for p in parts])
        return (">" if c.strict else ">=", _simplify(c.inside))
    return event(found)


class _Total(_Run):
    """The integral of the density itself: the formula is only there to name the variables."""

    def __init__(self, value, sources):
        super().__init__(True, value, sources)
        self.most = 700 if len(self.continuous) < 3 else 6000        # to see jumps soon

    def _worth(self, env):
        return Num(1)
