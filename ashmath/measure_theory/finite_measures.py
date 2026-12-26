"""Measures on finitely many points: exact, and with every idea of measure theory in them."""

from ..core.functions import ln
from ..core.num import Num
from ..topology.finite_spaces import _bits, _mask, _numbered
from .integrating import _all_with_more_digits, _real
from .sigma_algebras import SigmaAlgebra

__all__ = ["FiniteMeasure", "OuterMeasure"]


def _fraction(x):
    return _real(x, "a weight") if isinstance(x, str) else Num(x)


@_all_with_more_digits
class FiniteMeasure:
    """A measure on finitely many points. It can be signed or complex.

    Parameters
    ----------
    weights : dict or list
        ``{point: weight}``, or a list with the weights of the points 1, 2, 3 and so on. "1/3" works too.
    algebra : SigmaAlgebra, optional
        The sets that can be measured. All of them if you leave it out.

    Raises
    ------
    ValueError
        If the algebra has other points.

    See Also
    --------
    Measure : Measures on the real numbers.
    SigmaAlgebra : The sets.
    OuterMeasure : Makes a measure in Caratheodory's way.
    relative_entropy, measure_distance : Compare two measures.

    Notes
    -----
    ``mu(A)`` is the measure of the set A. ``mu + nu``, ``mu - nu`` and ``3*mu`` are measures too.
    FiniteMeasure.counting(points) gives each point 1, and FiniteMeasure.uniform(points) makes that a probability.

    Examples
    --------
    >>> die = FiniteMeasure.uniform(6)
    >>> die([2, 4, 6]), die.integral(lambda x: x)
    (Num('0.5'), Num('3.5'))
    >>> parity = SigmaAlgebra.from_function(6, lambda x: x % 2)
    >>> die.conditional_expectation(lambda x: x, parity)
    {1: Num('3'), 2: Num('4'), 3: Num('3'), 4: Num('4'), 5: Num('3'), 6: Num('4')}
    >>> die.is_independent([2, 4, 6], [1, 2, 3, 4]), die.is_independent([2, 4, 6], [1, 2, 3])
    (True, False)

    A signed measure, and where it is above and below 0:

    >>> charge = FiniteMeasure({"a": 3, "b": -1, "c": -4})
    >>> charge.hahn_decomposition() == ({"a"}, {"b", "c"})
    True
    >>> charge.total_variation()
    Num('8')

    The density of one measure to another:

    >>> FiniteMeasure([1, 2, 0]).radon_nikodym(FiniteMeasure([2, 2, 5]))
    {1: Num('0.5'), 2: Num('1'), 3: Num('0')}
    """

    def __init__(self, weights, algebra=None):
        if not isinstance(weights, dict):
            weights = {k + 1: w for k, w in enumerate(weights)}
        self._weights = {x: _fraction(w) for x, w in weights.items()}
        self._points, self._number = _numbered(list(weights))
        if algebra is None:
            algebra = SigmaAlgebra.power_set(self._points)
        elif set(algebra._number) != set(self._number):
            raise ValueError("the sigma-algebra needs the same points as the measure")
        self.algebra = algebra

    @classmethod
    def counting(cls, points):
        """Every point has weight 1, so the measure of a set is the number of its points."""
        return cls({x: 1 for x in _numbered(points)[0]})

    @classmethod
    def uniform(cls, points):
        """Every point has the same probability."""
        points = _numbered(points)[0]
        return cls({x: Num(1) / len(points) for x in points})

    @classmethod
    def dirac(cls, points, x):
        """All of the weight, 1, is in the point x."""
        points = _numbered(points)[0]
        if x not in points:
            raise ValueError(f"{x!r} is not one of the points")
        return cls({y: int(y == x) for y in points})

    @property
    def points(self):
        """All points, as a list."""
        return list(self._points)

    @property
    def weights(self):
        """The weight of each point, as a dict."""
        return dict(self._weights)

    def __repr__(self):
        shown = ", ".join(f"{x!r}: {w}" for x, w in self.weights.items())
        return f"<measure {{{shown}}}>"

    def _sum(self, points):
        return sum((self._weights[x] for x in points), Num(0))

    def measure(self, A):
        """The measure of a set of points. mu(A) is the same."""
        A = set(A)
        _mask(A, self._number)
        if A not in self.algebra:
            raise ValueError(f"{A} can't be measured, because it isn't in the sigma-algebra")
        return self._sum(A)

    __call__ = measure

    def total(self):
        """The measure of all points together."""
        return self._sum(self._points)

    def _atoms(self):
        """[(atom, its measure)]"""
        return [(a, self._sum(a)) for a in self.algebra.atoms()]

    def is_positive(self):
        """Is no set below 0?"""
        return all(w.is_real() and w >= 0 for _, w in self._atoms())

    def is_probability(self):
        """Is no set below 0, and the whole 1?"""
        return self.is_positive() and _same(self.total(), 1)

    def _need_positive(self):
        if not self.is_positive():
            raise ValueError("this only works for a measure that is never below 0")

    def outer_measure(self, A):
        """The smallest measure of a set around A, also if A itself can't be measured."""
        self._need_positive()
        return self._sum(self.algebra.hull(A))

    def inner_measure(self, A):
        """The largest measure of a set inside A."""
        self._need_positive()
        return self._sum(self.algebra.kernel(A))

    def null_set(self):
        """The largest set of measure 0 whose parts all have measure 0 too."""
        return {x for a, w in self._atoms() if not w for x in a}

    def completion(self):
        """The same measure, but all parts of null sets can be measured too."""
        blocks = []
        for a, w in self._atoms():
            blocks += [a] if w else [{x} for x in a]
        weights = {x: 0 if x in self.null_set() else w for x, w in self._weights.items()}
        return FiniteMeasure(weights, SigmaAlgebra._with_atoms(self._points, blocks))

    # ---- integrals ----

    def _values(self, f):
        if isinstance(f, dict):
            return {x: Num(f[x]) for x in self._points}
        return {x: Num(f(x)) for x in self._points}

    def _measurable(self, f):
        values = self._values(f)
        if not self.algebra.is_measurable(values.__getitem__):
            raise ValueError("this function can't be measured: it has different values on an atom of the sigma-algebra")
        return values

    def integral(self, f, over=None):
        """The integral of f, over all points or a set of them. f is a function or a dict."""
        values = self._measurable(f)
        if over is not None:
            self.measure(over)
        return sum((values[x] * self._weights[x] for x in (self._points if over is None else set(over))), Num(0))

    def norm(self, f, p=2):
        """The size of f in L^p. p can be inf, for the largest value outside of null sets."""
        from ..calculus.series import _infinite
        self._need_positive()
        values = self._measurable(f)
        if _infinite(p):
            nothing = self.null_set()
            return max((abs(v) for x, v in values.items() if x not in nothing), default=Num(0))
        p = _real(p, "p")
        if p <= 0:
            raise ValueError("p must be above 0")
        return sum((abs(v) ** p * self._weights[x] for x, v in values.items()), Num(0)) ** (1 / p)

    def inner(self, f, g):
        """The inner product of L^2, the integral of conjugate(f)*g."""
        f, g = self._measurable(f), self._measurable(g)
        return sum((f[x].conjugate() * g[x] * w for x, w in self._weights.items()), Num(0))

    # ---- decompositions ----

    def hahn_decomposition(self):
        """(P, N): no part of P is below 0, and no part of N is above 0."""
        atoms = self._atoms()
        if any(not w.is_real() for _, w in atoms):
            raise ValueError("a complex measure has no such parts")
        return {x for a, w in atoms if w >= 0 for x in a}, {x for a, w in atoms if w < 0 for x in a}

    def jordan_decomposition(self):
        """(plus, minus): two measures that are never below 0, live on different points, and have this one as
        their difference."""
        P, N = self.hahn_decomposition()
        return self.restrict(P), -1 * self.restrict(N)

    def total_variation(self):
        """The sum of the sizes |mu(A)| of all atoms: the norm of a measure."""
        return sum((abs(w) for _, w in self._atoms()), Num(0))

    def restrict(self, A):
        """The measure that only counts what is in A."""
        self.measure(A)
        return FiniteMeasure({x: w if x in A else 0 for x, w in self._weights.items()}, self.algebra)

    def _other(self, other):
        if not isinstance(other, FiniteMeasure):
            raise TypeError("this needs another FiniteMeasure")
        if set(other._number) != set(self._number):
            raise ValueError("both measures need the same points")
        return other

    def is_absolutely_continuous(self, other):
        """Has each null set of the other measure measure 0 here too? In symbols, mu << nu."""
        self._other(other)
        if self.algebra != other.algebra:
            raise ValueError("both measures need the same sigma-algebra")
        return other.null_set() <= self.null_set()

    def is_singular(self, other):
        """Do the two measures live on different points?"""
        return self.null_set() | self._other(other).null_set() == set(self._points)

    def lebesgue_decomposition(self, other):
        """(a, s) with this measure = a + s, where a is absolutely continuous to the other measure and s is
        singular to it."""
        nothing = self._other(other).null_set()
        return (FiniteMeasure({x: 0 if x in nothing else w for x, w in self._weights.items()}, self.algebra),
                FiniteMeasure({x: w if x in nothing else 0 for x, w in self._weights.items()}, self.algebra))

    def radon_nikodym(self, other):
        """The density of this measure to the other one, as a dict: this measure of A is the integral of it
        over A. It's 0 on the null set of the other one, where it could be anything."""
        if not self.is_absolutely_continuous(other):
            raise ValueError("there is no density: a null set of the other measure isn't one of this measure")
        density = {}
        for a in self.algebra.atoms():
            below = other._sum(a)
            density.update({x: self._sum(a) / below if below else Num(0) for x in a})
        return {x: density[x] for x in self._points}

    # ---- new measures ----

    def _with(self, other, sign):
        if not isinstance(other, FiniteMeasure):
            return NotImplemented
        self._other(other)
        return FiniteMeasure({x: w + sign * other._weights[x] for x, w in self._weights.items()},
                             self.algebra & other.algebra)

    def __add__(self, other):
        return self._with(other, 1)

    def __sub__(self, other):
        return self._with(other, -1)

    def __mul__(self, k):
        try:
            k = Num(k)
        except (TypeError, ValueError):
            return NotImplemented
        return FiniteMeasure({x: w * k for x, w in self._weights.items()}, self.algebra)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __eq__(self, other):
        """The same sigma-algebra, and the same measure for all of its sets?"""
        if not isinstance(other, FiniteMeasure):
            return NotImplemented
        return self.algebra == other.algebra and all(_same(w, other._sum(a)) for a, w in self._atoms())

    __hash__ = None

    def with_density(self, f):
        """The measure whose density to this one is f: the measure of A is the integral of f over A."""
        values = self._measurable(f)
        return FiniteMeasure({x: values[x] * w for x, w in self._weights.items()}, self.algebra)

    def pushforward(self, f):
        """The measure of the values of f: that of B is this measure of the points that f sends to B."""
        found = {}
        for x in self._points:
            found[f(x)] = found.get(f(x), Num(0)) + self._weights[x]
        if not SigmaAlgebra.from_function(self._points, f) <= self.algebra:
            raise ValueError("this function can't be measured: it has different values on an atom of the sigma-algebra")
        return FiniteMeasure(found)

    def product(self, other):
        """The product measure, whose points are the pairs."""
        return FiniteMeasure({(x, y): a * b for x, a in self._weights.items() for y, b in other._weights.items()},
                             self.algebra.product(other.algebra))

    # ---- probability ----

    def conditional(self, A):
        """The probability when you know that A happened: that of B is mu(A & B)/mu(A)."""
        size = self.measure(A)
        if not size:
            raise ValueError("this set has measure 0")
        return self.restrict(A) * (1 / size)

    def conditional_expectation(self, f, algebra):
        """The best guess of f when you only know which sets of a smaller sigma-algebra happened, as a dict. It's
        the mean of f on each atom, and on null sets it's 0."""
        self._need_positive()
        if not algebra <= self.algebra:
            raise ValueError("this needs a smaller sigma-algebra than that of the measure")
        values, found = self._measurable(f), {}
        for a in algebra.atoms():
            size = self._sum(a)
            mean = sum((values[x] * self._weights[x] for x in a), Num(0)) / size if size else Num(0)
            found.update({x: mean for x in a})
        return {x: found[x] for x in self._points}

    def martingale(self, f, filtration):
        """The conditional expectations of f for a list of larger and larger sigma-algebras."""
        filtration = list(filtration)
        if any(not F <= G for F, G in zip(filtration, filtration[1:])):
            raise ValueError("each sigma-algebra must be part of the next one")
        return [self.conditional_expectation(f, F) for F in filtration]

    def is_independent(self, *events):
        """Are these sets, or these sigma-algebras, independent? The probability that any of them happen together
        must be the product of theirs."""
        if not self.is_probability():
            raise ValueError("this needs a probability measure")
        algebras = [e if isinstance(e, SigmaAlgebra) else SigmaAlgebra(self._points, [e]) for e in events]
        groups = [(set(self._points), Num(1))]
        for F in algebras:
            if not F <= self.algebra:
                raise ValueError("one of these can't be measured")
            groups = [(a & b, p * self._sum(b)) for a, p in groups for b in F.atoms()]
        return all(_same(self._sum(a), p) for a, p in groups)

    def entropy(self):
        """The entropy: the sum of -p*ln(p) over the probabilities of the atoms."""
        if not self.is_probability():
            raise ValueError("this needs a probability measure")
        return -sum((w * ln(w) for _, w in self._atoms() if w), Num(0))

    # ---- ergodic theory ----

    def is_invariant(self, f):
        """Does the map f from points to points keep the measure of every set?"""
        found = {x: Num(0) for x in self._points}
        for x in self._points:
            _mask([f(x)], self._number)
            found[f(x)] += self._weights[x]
        return all(_same(sum((found[x] for x in a), Num(0)), w) for a, w in self._atoms())

    def is_ergodic(self, f):
        """For a map f that keeps the measure: can it not be split? Every set that f keeps must have measure 0 or
        all of it. Then the mean over a path is the mean over the space."""
        if not self.is_invariant(f):
            raise ValueError("this map doesn't keep the measure")
        self._need_positive()
        groups = SigmaAlgebra.power_set(self._points)
        for x in self._points:                            # join each point with where it goes
            pair = {x, f(x)}
            rest = [{y} for y in self._points if y not in pair]
            groups = groups & SigmaAlgebra._with_atoms(self._points, [pair] + rest)
        return sum(1 for a in (groups & self.algebra).atoms() if self._sum(a)) <= 1


def _same(a, b):
    return abs(a - b) <= Num(10) ** (5 - Num.precision) * max(abs(a), abs(b), Num(1))


@_all_with_more_digits
class OuterMeasure:
    """A size for every set of finitely many points, from which Caratheodory's way makes a measure.

    Parameters
    ----------
    points : int or list
        The points. A whole number n stands for 1, 2, ..., n.
    size : function
        ``size(A)`` gives the outer measure of a set A, as a frozenset.

    Raises
    ------
    ValueError
        If this isn't an outer measure. It must be 0 for the empty set, never smaller for a larger set, and for a
        union at most the sum.

    See Also
    --------
    FiniteMeasure : What measure() gives.

    Notes
    -----
    OuterMeasure.from_cover(points, costs) takes the cost of some sets, and the outer measure of A is what the cheapest
    cover of A costs. That's how Lebesgue's measure comes from the lengths of intervals.

    All sets are checked, so it takes 10 points at most.

    Examples
    --------
    >>> mu = OuterMeasure(3, lambda A: min(len(A), 1))
    >>> mu.measurable_sets().sets()
    [set(), {1, 2, 3}]
    >>> mu = OuterMeasure.from_cover(4, [([1, 2], 3), ([3], 1), ([4], 1), ([3, 4], 5)])
    >>> mu([1]), mu([3, 4])
    (Num('3'), Num('2'))
    >>> mu.measurable_sets().atoms()
    [{1, 2}, {3}, {4}]
    >>> mu.measure()([1, 2, 3])
    Num('4')
    """

    def __init__(self, points, size):
        self._points, self._number = _numbered(points)
        n = len(self._points)
        if n > 10:
            raise ValueError("this takes 10 points at most")
        self._sizes = [Num(size(frozenset(self._points[k] for k in _bits(m)))) for m in range(1 << n)]
        s = self._sizes
        if s[0]:
            raise ValueError("this isn't an outer measure: the empty set must have size 0")
        # Adding one point at a time is enough for the order. For unions, disjoint ones are enough.
        if any(s[m] > s[m | 1 << k] for m in range(1 << n) for k in range(n)):
            raise ValueError("this isn't an outer measure: a set is larger than one around it")
        for m in range(1 << n):
            part = m
            while part:
                if s[m] > s[part] + s[m ^ part] and not _same(s[m], s[part] + s[m ^ part]):
                    raise ValueError("this isn't an outer measure: a union is larger than its parts together")
                part = (part - 1) & m

    @classmethod
    def from_cover(cls, points, costs):
        """The one that covers sets as cheaply as possible. costs is a list of (set, cost)."""
        points, number = _numbered(points)
        costs = [(_mask(A, number), _fraction(c)) for A, c in costs]
        if any(c < 0 for _, c in costs):
            raise ValueError("a cost can't be below 0")
        best = {0: Num(0)}
        everything = (1 << len(points)) - 1
        for A, c in costs:                                # what can be covered exactly, and for how much
            for m, d in list(best.items()):
                if m | A not in best or best[m | A] > c + d:
                    best[m | A] = c + d
        if everything not in best:
            raise ValueError("these sets don't cover all points")
        return cls(points, lambda A: min(c for m, c in best.items() if _mask(A, number) & ~m == 0))

    def __call__(self, A):
        """The outer measure of the set A."""
        return self._sizes[_mask(A, self._number)]

    def __repr__(self):
        return f"<outer measure on {len(self._points)} points>"

    def measurable_sets(self):
        """The sets E that split every set A cleanly: mu(A) = mu(A & E) + mu(A - E). They are a SigmaAlgebra."""
        s = self._sizes
        good = [e for e in range(len(s)) if all(_same(s[a], s[a & e] + s[a & ~e]) for a in range(len(s)))]
        return SigmaAlgebra(self._points, [[self._points[k] for k in _bits(e)] for e in good])

    def measure(self):
        """The FiniteMeasure on the measurable sets."""
        F = self.measurable_sets()
        weights = {}
        for a in F.atoms():                               # only the sum over an atom counts
            weights.update({x: self(a) / len(a) for x in a})
        return FiniteMeasure({x: weights[x] for x in self._points}, F)
