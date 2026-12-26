"""Measures on the real numbers: densities, points with weight, and Cantor's measure, which is neither."""

from bisect import bisect_left

from ..calculus.series import _infinite, inf, nsum
from ..core.expressions import _Formula, _trace
from ..core.functions import ceil, cos, exp, floor, ln, pi, sin, sqrt
from ..core.num import I, Num
from ..topology.real_sets import RealSet
from .integrating import (
    _as_set, _ends, _integrate, _is_unbounded, _largest, _looks, _of_numbers, _real, _rounded, _where_positive)

__all__ = ["Measure", "ProductMeasure", "lebesgue_measure", "dirac_measure", "counting_measure", "cantor_measure",
           "gaussian_measure", "stieltjes_measure"]


def _text(f):
    """A function as text, if it can be written as a formula."""
    if not callable(f):
        return str(f)
    tree, var = _trace(f)
    return "a function" if tree is None else _Formula(tree, var).text.replace(var[0], "x") if var == ["x"] or var == ("x",) \
        else repr(_Formula(tree, var))


def _call(f, x):
    return Num(f(x)) if callable(f) else Num(f)


def _cylinder(f, low, high, precision, S=None, breaks=(), depth=0):
    """The mean of f on [low, high] in Cantor's measure. With S, f counts as 0 outside of it."""
    if S is not None or breaks:
        here = RealSet.interval(low, high, "[]")
        inside = here if S is None else here & S
        if not inside or inside == RealSet(low) or inside == RealSet(high):
            return Num(0)
        if inside != here or any(low < b < high for b in breaks):
            if depth > 3.4 * precision + 5:
                return Num(0)
            third = (high - low) / 3
            return (_cylinder(f, low, low + third, precision, S, breaks, depth + 1)
                    + _cylinder(f, high - third, high, precision, S, breaks, depth + 1)) / 2
    # Means over the middles of 2**n parts. The error is c1/9**n + c2/81**n + ..., which Richardson's way takes out.
    middles, third, rows = [Num(1) / 2], Num(1), []
    for n in range(11):
        total = sum((Num(f(low + (high - low) * m)) for m in middles), Num(0)) / len(middles)
        row = [total]
        for k, better in enumerate(rows[-1] if rows else []):
            row.append(row[-1] + (row[-1] - better) / (9 ** (k + 1) - 1))
        if n > 3 and abs(row[-1] - rows[-1][-1]) <= Num(10) ** -(precision + 1) * max(abs(row[-1]), Num(10) ** -precision):
            return row[-1]
        rows.append(row)
        middles = [m / 3 for m in middles] + [1 - m / 3 for m in middles]
    return row[-1]


class Measure:
    """A measure on the real numbers, also a signed one.

    Parameters
    ----------
    density : function or number, optional
        The density: the measure of a set is the integral of it over the set.
    on : RealSet, str or pair, optional
        Where the density counts, like "[0, 1]" or (0, 1). It's 0 outside. All real numbers if you leave it out.
    atoms : dict, optional
        Points that have a weight of their own, as ``{point: weight}``.
    breaks : list, optional
        Places inside where the density jumps, has a corner or blows up.

    See Also
    --------
    lebesgue_measure, dirac_measure, counting_measure, cantor_measure, gaussian_measure : Ready-made ones.
    stieltjes_measure : From a function that goes up.
    FiniteMeasure : On finitely many points, all of it exact.
    ProductMeasure : In the plane and in space.
    lebesgue_integral, LebesgueSpace, measure_distance : Use measures.

    Notes
    -----
    ``mu(S)`` is the measure of S, which is a RealSet, a text like "[0, 1)" or a number. ``mu + nu``, ``mu - nu`` and
    ``3*mu`` are measures too. Measure.discrete(f, start, end) gives the whole number n the weight f(n).

    Integrals are worked out to 15 digits, like those of integral(). If one is infinite, the answer is inf.

    Examples
    --------
    >>> mu = Measure(lambda x: 2*x, "[0, 1]", atoms={3: 1})
    >>> mu
    <measure: density 2*x on [0, 1], weight 1 at 3>
    >>> mu("[0, 0.5]"), mu(3), mu.total()
    (Num('0.25'), Num('1'), Num('2'))
    >>> mu.integral(lambda x: x)
    Num('3.66666666666667')

    Lebesgue's decomposition, and a density of one measure to another:

    >>> smooth, points, rest = mu.lebesgue_decomposition()
    >>> points
    <measure: weight 1 at 3>
    >>> h = Measure(lambda x: x**2, "[0, 1]").radon_nikodym(mu)
    >>> h(0.5), h(3)
    (Num('0.25'), Num('0'))

    The parts above and below 0 of a signed measure:

    >>> plus, minus = Measure(cos, (0, pi())).jordan_decomposition()
    >>> plus.total(), minus.total()
    (Num('1'), Num('1'))
    """

    def __init__(self, density=None, on=None, atoms=None, breaks=()):
        self._densities, self._cantor, self._series, self._cdfs = [], [], [], []
        self._atoms = {}
        for x, w in (atoms or {}).items():
            x, w = _real(x, "an atom"), _real(w, "a weight") if isinstance(w, str) else Num(w)
            self._atoms[x] = self._atoms.get(x, Num(0)) + w
        if density is not None:
            if not callable(density):
                density = Num(density)
            self._densities.append((density, _as_set(on), tuple(sorted(_real(b, "a break") for b in breaks))))

    @classmethod
    def _of(cls, densities=(), atoms=None, series=(), cantor=()):
        new = cls()
        new._densities, new._series, new._cantor = list(densities), list(series), list(cantor)
        new._atoms = {x: w for x, w in (atoms or {}).items() if w}
        return new

    @classmethod
    def discrete(cls, weight, start=0, end=inf):
        """Each whole number n from start to end gets weight(n). start can be -inf and end can be inf."""
        if not _infinite(start) and not _infinite(end):
            return cls(atoms={n: weight(n) for n in range(int(start), int(end) + 1)})
        return cls._of(series=[(weight, start, end)])

    def __repr__(self):
        parts = [f"density {_text(f)} on {S}" for f, S, _ in self._densities]
        if len(self._atoms) > 6:
            parts.append(f"weights at {len(self._atoms)} points")
        else:
            parts += [f"weight {w} at {x}" for x, w in sorted(self._atoms.items(), key=lambda p: p[0])]
        parts += [f"weights at whole numbers from {a} to {b}" for _, a, b in self._series]
        parts += [f"{'' if w == 1 else f'{w}*'}Cantor's measure on [{a}, {b}]" for w, a, b, _ in self._cantor]
        return f"<measure: {', '.join(parts) or '0'}>"

    # ---- sizes and integrals ----

    def _whole_numbers(self, S):
        """(weight, first, last) for the whole numbers of each series that are in S."""
        for weight, start, end in self._series:
            for a, b in S._pairs():
                low = -inf if a[0] else (ceil(a[1]) if not a[2] or not a[1].is_integer() else a[1] + 1)
                high = inf if b[0] else (floor(b[1]) if b[2] or not b[1].is_integer() else b[1] - 1)
                if not _infinite(start) and (_infinite(low) or low < start):
                    low = Num(start)
                if not _infinite(end) and (_infinite(high) or high > end):
                    high = Num(end)
                if _infinite(low) or _infinite(high) or low <= high:
                    yield weight, low if _infinite(low) else int(low), high if _infinite(high) else int(high)

    def _add_up(self, f, S, precision, positive):
        """The integral of f over S. f is None for the number 1."""
        total = Num(0)
        for x, w in self._atoms.items():
            if x in S:
                total += w if f is None else w * Num(f(x))
        for weight, low, high in self._whole_numbers(S):
            term = weight if f is None else lambda n, w=weight: w(n) * f(Num(n))
            try:
                total += nsum(term, low, high) if not (_infinite(low) and _infinite(high)) else \
                    nsum(term, 0, inf) + nsum(lambda n, t=term: t(-n), 1, inf)
            except ArithmeticError:
                if positive:
                    return inf
                raise
        for density, D, breaks in self._densities:
            here = D & S
            if f is None and not callable(density):
                if not density or not any(True for _ in _ends(here)):
                    continue
                if not here.is_bounded():
                    if positive:
                        return inf
                    raise ArithmeticError("this measure is infinite")
                total += density * here.length()
                continue
            g = density if f is None else (lambda x, d=density: _call(d, x) * f(x))
            part = _integrate(g, here, breaks + tuple(_breaks_of(f)), precision, positive)
            if _is_unbounded(part):
                return inf
            total += part
        for w, a, b, where in self._cantor:
            if f is None:
                from .cantor_sets import cantor_function
                for low, high in _ends(where & S):
                    total += w * ((1 if _infinite(high) else cantor_function((high - a) / (b - a)))
                                  - (0 if _infinite(low) else cantor_function((low - a) / (b - a))))
                continue
            total += w * _cylinder(f or (lambda x: Num(1)), a, b, precision, where & S, tuple(_breaks_of(f)))
        return total

    def _is_plus(self):
        """Is no part of it below 0, as far as one can see?"""
        if any(not w.is_real() or w < 0 for w in self._atoms.values()) or any(w < 0 for w, *_ in self._cantor):
            return False
        if any(Num(w(n)).real < 0 for w, a, b in self._series for n in range(int(0 if _infinite(a) else a), 20)
               if _infinite(b) or n <= b):
            return False
        if len(self._densities) > 1:
            f, S, breaks = self._one_density()
            return self._no_minus(f, S)
        return all(self._no_minus(f, S) for f, S, _ in self._densities)

    @staticmethod
    def _no_minus(f, S):
        if not callable(f):
            return f.is_real() and f >= 0
        for a, b in _ends(S):
            for x in _looks(a, b, 60):
                try:
                    v = Num(f(x))
                except ZeroDivisionError:
                    continue
                if v.imag or v.real < 0:
                    return False
        return True

    def measure(self, S):
        """The measure of a set of real numbers. mu(S) is the same."""
        S = _as_set(S)
        value = self._add_up(None, S, 15, self._is_plus())
        # The cdf of Cantor's measure is so steep that an end with 50 digits only gives about 30.
        return _rounded(value, 15, sum(abs(w) for w, *_ in self._cantor)) if self._cantor or \
            any(callable(f) for f, *_ in self._densities) else value

    __call__ = measure

    def total(self):
        """The measure of all real numbers."""
        return self.measure(None)

    def is_probability(self):
        """Is no part of it below 0, and the whole 1?"""
        total = self.total() if self._is_plus() else inf
        return not _is_unbounded(total) and abs(total - 1) < Num("1e-13")

    def integral(self, f, over=None, breaks=(), precision=15):
        """The integral of f, over all numbers or a set. breaks has the places where f jumps or blows up."""
        S = _as_set(over)
        if breaks:
            f = _Broken(f, breaks)
        plus = self._is_plus() and all(self._no_minus(f, D & S) for _, D, _ in self._densities) \
            and all(Num(f(Num(n))).real >= 0 for _, a, b in self._whole_numbers(S)
                    for n in (range(0, 20) if _infinite(a) and _infinite(b) else range(b - 20, b) if _infinite(a) else range(a, a + 20)))
        return _rounded(self._add_up(f, S, precision, plus), precision)

    def norm(self, f, p=2, breaks=()):
        """The size of f in L^p of this measure. inf if it's infinite, and p itself can be inf too."""
        if _infinite(p):
            sizes = [abs(Num(f(x))) for x in self._atoms]
            for g, S, b in self._densities:
                there = _where_positive(lambda x: abs(_call(g, x)), S, b) if callable(g) else S
                top = _largest(lambda x: abs(Num(f(x))), there, tuple(b) + tuple(_real(x) for x in breaks))
                if _is_unbounded(top):
                    return inf
                sizes.append(top)
            for _, a, b in self._series:
                near = [n for n in range(-300, 301) if (_infinite(a) or n >= a) and (_infinite(b) or n <= b)]
                sizes += [abs(Num(f(Num(n)))) for n in near]
            for _, a, b, where in self._cantor:
                ends = [a, b]
                for _ in range(8):
                    ends = [a + (x - a) / 3 for x in ends] + [b - (b - x) / 3 for x in ends]
                sizes += [abs(Num(f(x))) for x in ends if x in where]
            return max(sizes, default=Num(0))
        p = _real(p, "p")
        if p <= 0:
            raise ValueError("p must be above 0")
        size = (self if self._is_plus() else self.variation()).integral(
            lambda x: abs(Num(f(x))) ** p, breaks=breaks, precision=18)
        return size if _is_unbounded(size) else _rounded(size ** (1 / p))

    def inner(self, f, g, breaks=()):
        """The inner product of L^2, the integral of conjugate(f)*g."""
        return self.integral(lambda x: _conjugate(f(x)) * g(x), breaks=breaks)

    # ---- of a probability ----

    def cdf(self, x):
        """The measure of all numbers up to x."""
        x = _real(x, "x")
        if not any(callable(f) for f, *_ in self._densities):
            return self.measure(RealSet.interval(-inf, x, "(]"))
        return _rounded(self._cdf(x), 15, 1)

    def _cdf(self, x):
        """cdf(x) with 20 digits after the point. It starts from the closest x that is known already."""
        rest = Num(0)
        if self._atoms or self._series or self._cantor:
            rest = Measure._of(atoms=self._atoms, series=self._series, cantor=self._cantor).measure(RealSet.interval(-inf, x, "(]"))
        if not self._densities:
            return rest
        k = bisect_left(self._cdfs, x, key=lambda p: p[0])
        near = [p for p in self._cdfs[max(k - 1, 0):k + 1]]
        p, value = min(near, key=lambda p: abs(p[0] - x)) if near else (None, None)
        smooth = Measure._of(self._densities)
        if near and p != x:
            value += (1 if p < x else -1) * smooth._add_up(None, RealSet.interval(min(p, x), max(p, x)), 20, False)
        elif not near:
            value = smooth._add_up(None, RealSet.interval(-inf, x), 20, self._is_plus())
        if _is_unbounded(value) or _is_unbounded(rest):
            return inf
        if p != x:
            self._cdfs.insert(k, (x, value))
        return value + rest

    def quantile(self, p):
        """The smallest x where cdf(x) is at least p."""
        p, total = _real(p, "p"), self.total()
        if _is_unbounded(total) or not self._is_plus():
            raise ValueError("this needs a finite measure that is never below 0")
        if not 0 < p < total:
            raise ValueError(f"p must be between 0 and the whole measure, {total}")
        low, high = Num(-1), Num(1)
        cdf = self._cdf
        while cdf(low) >= p:
            low *= 2
        while cdf(high) < p:
            high *= 2
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (low, middle) if cdf(middle) >= p else (middle, high)
        near = [x for x in self._atoms if abs(x - high) <= Num("1e-13") * max(abs(x), Num(1))]
        return near[0] if near else _rounded(high, 14, 1)

    def moment(self, n, center=0):
        """The integral of (x - center)**n."""
        center = _real(center, "the center")
        return self.integral(lambda x: (x - center) ** n if n else Num(1))

    def mean(self):
        """The mean: the first moment, divided by the whole measure."""
        return _rounded(self.moment(1) / self.total())

    def variance(self):
        """The variance: the mean square of the distance to the mean."""
        return _rounded(self.moment(2, self.mean()) / self.total())

    def entropy(self):
        """The entropy: the integral of -f*ln(f) for the density f, or the sum of -p*ln(p) for points."""
        if self._cantor or bool(self._densities) + bool(self._atoms or self._series) > 1:
            raise ValueError("this needs a measure with only a density or only points")
        if not self._densities:
            return -self._add_up(lambda x: ln(self._weight_at(x)), _as_set(None), 15, False)
        f, S, breaks = self._one_density()
        return _rounded(-_integrate(lambda x: (lambda v: v * ln(v) if v else v)(_call(f, x)), S, breaks))

    def _weight_at(self, x):
        total = self._atoms.get(x, Num(0))
        if x.is_integer():
            total += sum((Num(w(int(x))) for w, a, b in self._series
                          if (_infinite(a) or x >= a) and (_infinite(b) or x <= b)), Num(0))
        return total

    def characteristic_function(self, t):
        """The Fourier transform of the measure: the integral of exp(i*t*x)."""
        t = _real(t, "t")
        return self.integral(lambda x: cos(t * x)) + I * self.integral(lambda x: sin(t * x)) if t else self.total() + 0

    def stieltjes_transform(self, z):
        """The integral of 1/(x - z). It says everything about the measure: see stieltjes_inversion."""
        z = Num(z)
        return self.integral(lambda x: 1 / (x - z))

    # ---- parts ----

    def _one_density(self):
        """All densities as one: (f, where, breaks)."""
        if len(self._densities) == 1:
            return self._densities[0]
        parts, S, breaks = list(self._densities), RealSet(), set()
        for _, D, b in parts:
            S = S | D
            breaks |= set(b) | {x for pair in _ends(D) for x in pair if not _infinite(x)}
        return (lambda x: sum((_call(f, x) for f, D, _ in parts if Num(x) in D), Num(0))), S, tuple(sorted(breaks))

    def density(self, x):
        """The density at x, without the points that have a weight."""
        return self._one_density()[0](Num(x)) if len(self._densities) > 1 else \
            sum((_call(f, Num(x)) for f, S, _ in self._densities if Num(x) in S), Num(0))

    @property
    def atoms(self):
        """The points with a weight, as a dict. Those of Measure.discrete(...) aren't in it if they never end."""
        return dict(self._atoms)

    def support(self):
        """The smallest closed set that has everything in it. Cantor's measure counts with its whole interval."""
        S = RealSet(*self._atoms)
        for f, D, breaks in self._densities:
            S = S | (D if not callable(f) else _where_positive(lambda x, f=f: abs(_call(f, x)), D, breaks))
        for _, a, b, where in self._cantor:
            S = S | (RealSet.interval(a, b, "[]") & where)
        if self._series:
            raise ValueError("this measure has weight at endlessly many whole numbers")
        return S.closure()

    def lebesgue_decomposition(self, other=None):
        """(smooth, points, rest), whose sum is the measure: the part with a density, the points with a weight, and
        what has neither, like Cantor's measure. With another measure, it's (a, s): a has a density to the other
        one, and s lives where the other one has nothing."""
        if other is None:
            return (Measure._of(self._densities), Measure._of(atoms=self._atoms, series=self._series),
                    Measure._of(cantor=self._cantor))
        if self._series or other._series:
            raise ValueError("this doesn't work with weights at endlessly many whole numbers")
        near = {x: w for x, w in self._atoms.items() if x in other._atoms}
        far = {x: w for x, w in self._atoms.items() if x not in other._atoms}
        same = [c for c in self._cantor if any(c[1:] == d[1:] for d in other._cantor)]
        alone = [c for c in self._cantor if c not in same]
        inside, outside = [], []
        if other._densities:
            g, D, b = other._one_density()
            there = _where_positive(lambda x: abs(_call(g, x)), D, b) if callable(g) else D if g else RealSet()
        else:
            there = RealSet()
        for f, S, breaks in self._densities:
            inside += [(f, S & there, breaks)] if any(True for _ in _ends(S & there)) else []
            outside += [(f, S - there, breaks)] if any(b == inf or a == -inf or b - a > Num("1e-20")
                                                       for a, b in _ends(S - there)) else []
        return Measure._of(inside, near, cantor=same), Measure._of(outside, far, cantor=alone)

    def is_absolutely_continuous(self, other=None):
        """Has every set with measure 0 for the other one measure 0 here too? The other one is Lebesgue's measure if
        you leave it out."""
        if other is None:
            return not (self._atoms or self._series or self._cantor)
        s = self.lebesgue_decomposition(other)[1]
        return not (s._densities or s._atoms or s._cantor)

    def is_singular(self, other=None):
        """Do the two measures live on sets that don't overlap? The other one is Lebesgue's measure if you leave it
        out."""
        if other is None:
            return not self._densities
        a = self.lebesgue_decomposition(other)[0]
        return not (a._densities or a._atoms or a._cantor)

    def radon_nikodym(self, other):
        """The density of this measure to the other one, as a function h: this measure of S is the integral of h over S
        in the other one."""
        if not self.is_absolutely_continuous(other):
            raise ValueError("there is no density: some set has measure 0 for the other measure, but not here")
        ours, theirs = dict(self._atoms), dict(other._atoms)
        if self._cantor or other._cantor:
            raise ValueError("this only works for densities and points")

        def h(x):
            x = Num(x)
            if x in theirs:
                return ours.get(x, Num(0)) / theirs[x]
            below = other.density(x)
            return self.density(x) / below if below else Num(0)
        return h

    def hahn_decomposition(self):
        """(P, N): RealSets that fill the line, with nothing below 0 in P and nothing above 0 in N."""
        if self._series:
            raise ValueError("this doesn't work with weights at endlessly many whole numbers")
        N = RealSet()
        if self._densities:
            f, S, breaks = self._one_density()
            N = _where_positive(lambda x: -_call(f, x), S, breaks) if callable(f) else S if f < 0 else N
        for w, a, b, where in self._cantor:
            here = RealSet.interval(a, b, "[]") & where
            if self._densities or any(v * w < 0 and here & RealSet.interval(c, d, "[]") for v, c, d, _ in self._cantor):
                raise ValueError("this doesn't work for Cantor's measure together with others")
            N = N | here if w < 0 else N
        for x, w in self._atoms.items():
            N = N - RealSet(x) if w > 0 else N | RealSet(x)
        return ~N, N

    def jordan_decomposition(self):
        """(plus, minus): two measures that are never below 0, with this one as their difference."""
        if self._is_plus():
            return self, Measure()
        P, N = self.hahn_decomposition()
        return self.restrict(P), -1 * self.restrict(N)

    def variation(self):
        """The measure |mu|, the sum of the two parts from jordan_decomposition()."""
        plus, minus = self.jordan_decomposition()
        return plus + minus

    def total_variation(self):
        """The whole of variation(), which is the norm of a signed measure."""
        plus, minus = (part.total() for part in self.jordan_decomposition())
        return inf if _is_unbounded(plus) or _is_unbounded(minus) else plus + minus

    def restrict(self, S):
        """The measure that only counts what is in S."""
        S = _as_set(S)
        atoms = {x: w for x, w in self._atoms.items() if x in S}
        series = []
        for weight, low, high in self._whole_numbers(S):
            if _infinite(low) or _infinite(high):
                series.append((weight, low, high))
            else:
                atoms.update({Num(n): atoms.get(Num(n), Num(0)) + Num(weight(n)) for n in range(low, high + 1)})
        return Measure._of([(f, D & S, b) for f, D, b in self._densities if any(True for _ in _ends(D & S))], atoms, series,
                           [(w, a, b, where & S) for w, a, b, where in self._cantor if where & S & RealSet.interval(a, b, "[]")])

    # ---- new measures ----

    def __add__(self, other):
        if not isinstance(other, Measure):
            return NotImplemented
        atoms = dict(self._atoms)
        for x, w in other._atoms.items():
            atoms[x] = atoms.get(x, Num(0)) + w
        return Measure._of(self._densities + other._densities, atoms, self._series + other._series, self._cantor + other._cantor)

    def __mul__(self, k):
        try:
            k = Num(k)
        except (TypeError, ValueError):
            return NotImplemented
        if not k:
            return Measure()
        return Measure._of([(_scaled(f, k), S, b) for f, S, b in self._densities], {x: k * w for x, w in self._atoms.items()},
                           [(_scaled(w, k), a, b) for w, a, b in self._series], [(k * w, a, b, S) for w, a, b, S in self._cantor])

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -1 * other if isinstance(other, Measure) else NotImplemented

    def with_density(self, f):
        """The measure whose density to this one is f: the measure of S is the integral of f over S in this one."""
        if self._cantor:
            raise ValueError("this only works for densities and points")
        return Measure._of([(_times(f, g), S, b) for g, S, b in self._densities], {x: w * Num(f(x)) for x, w in self._atoms.items()},
                           [(lambda n, w=w: w(n) * f(n), a, b) for w, a, b in self._series])

    def pushforward(self, f, inverse=None):
        """The measure of the values of f: that of S is this measure of all x with f(x) in S. If the measure has a density,
        f must always go up or always go down, and this needs its inverse, except for f like lambda x: a*x + b."""
        b = Num(f(Num(0))) if _defined(f, 0) else None
        a = Num(f(Num(1))) - b if b is not None and _defined(f, 1) else Num(0)
        straight = bool(a) and all(_defined(f, x) and abs(Num(f(x)) - a * x - b) <= Num("1e-40") * (abs(a) + abs(b))
                                   for x in (Num(2), Num("-3.7"), Num("0.3")))
        if self._series:
            raise ValueError("this doesn't work with weights at endlessly many whole numbers")
        atoms = {}
        for x, w in self._atoms.items():
            y = Num(f(x))
            atoms[y] = atoms.get(y, Num(0)) + w
        if (self._cantor or (self._densities and inverse is None)) and not straight:
            raise ValueError("this needs the inverse of f, as in pushforward(exp, ln)" if not self._cantor else
                             "for Cantor's measure, f must be like lambda x: a*x + b")
        from ..calculus.derivatives import derivative
        densities = []
        for g, S, breaks in self._densities:
            if straight:
                new = _scaled(g, 1 / abs(a)) if not callable(g) else (lambda y, g=g: g((y - b) / a) / abs(a))
            else:
                slope = derivative(inverse)
                new = (lambda y, g=g, slope=slope: _call(g, inverse(y)) * abs(slope(y)))
            densities.append((new, _image(f, S), tuple(sorted(Num(f(x)) for x in breaks))))
        cantor = [(w, min(a * p + b, a * q + b), max(a * p + b, a * q + b), _image(f, S)) for w, p, q, S in self._cantor]
        return Measure._of(densities, atoms, cantor=cantor)

    def convolve(self, other):
        """The measure of x + y, if x and y are chosen on their own from the two measures. For two densities, each value
        of the new one is an integral, so integrals of that take a few seconds."""
        out = Measure()
        for one, two in ((self, other), (other, self)):
            for x, w in one._atoms.items():
                if two._densities or two._cantor:
                    moved = Measure._of(two._densities, cantor=two._cantor).pushforward(lambda y, x=x: y + x)
                    out = out + w * moved
                if two._series:
                    if not x.is_integer():
                        raise ValueError("this doesn't work with weights at endlessly many whole numbers")
                    out = out + Measure._of(series=[(lambda n, w=w, v=v, x=int(x): w * v(n - x), a + int(x), b + int(x))
                                                    for v, a, b in two._series])
        for x, w in self._atoms.items():
            for y, v in other._atoms.items():
                out = out + Measure(atoms={x + y: w * v})
        for v, a, b in self._series:
            for w, c, d in other._series:
                if _infinite(a) or _infinite(c):
                    raise ValueError("this only works for weights that start somewhere")
                out = out + Measure._of(series=[(lambda n, v=v, w=w, a=a, b=b, c=c, d=d: sum(
                    (Num(v(k)) * w(int(n) - k) for k in range(int(a), int(n) - int(c) + 1) if (_infinite(b) or k <= b) and (_infinite(d) or n - k <= d)),
                    Num(0)), a + c, inf if _infinite(b) or _infinite(d) else b + d)])
        if (self._series and (other._densities or other._cantor)) or (other._series and (self._densities or self._cantor)) \
                or (self._cantor and other._cantor):
            raise ValueError("this works for densities, points, and one of Cantor's measures at most")
        for f, S, breaks in self._densities:
            for g, D, more in other._densities:
                out._densities.append(_convolved(f, S, breaks, g, D, more))
        for one, two in ((self, other), (other, self)):
            for w, a, b, where in one._cantor:
                for g, D, breaks in two._densities:
                    cuts = [x for pair in _ends(D) for x in pair if not _infinite(x)] + list(breaks)
                    out._densities.append((_of_numbers(lambda x, w=w, a=a, b=b, where=where, g=g, D=D, cuts=cuts: w * _cylinder(
                        lambda y: _call(g, x - y) if x - y in D else Num(0), a, b, 28, where, [x - c for c in cuts])),
                        _sums(RealSet.interval(a, b, "[]"), D), tuple(sorted({c + e for c in cuts for e in (a, b)}))))
        return out


class _Broken:
    """A function together with the places where it isn't smooth."""

    def __init__(self, f, breaks):
        self.f, self.breaks = f, tuple(_real(b, "a break") for b in breaks)

    def __call__(self, x):
        return self.f(x)


def _breaks_of(f):
    return f.breaks if isinstance(f, _Broken) else ()


def _conjugate(v):
    return v.conjugate() if hasattr(v, "conjugate") else v


def _defined(f, x):
    try:
        return Num(f(Num(x))).is_real()
    except (ArithmeticError, ValueError):
        return False


def _scaled(f, k):
    return (lambda x: k * f(x)) if callable(f) else k * f


def _times(f, g):
    return (lambda x: f(x) * g(x)) if callable(g) else f if g == 1 else (lambda x: f(x) * g)


def _image(f, S):
    """The values of a function that goes up, or down, on a RealSet."""
    from ..calculus.limits import limit
    out = RealSet()
    for a, b in S._pairs():
        ends = []
        for cut, inside, side in ((a, not a[2], 1), (b, bool(b[2]), -1)):
            try:
                y = f(cut[1]) if not cut[0] and inside else limit(f, cut[1] if not cut[0] else inf if cut[0] > 0 else -inf,
                                                                   0 if cut[0] else side)
            except ArithmeticError:                     # it goes to inf or -inf
                near = Num(10) ** 40 * cut[0] if cut[0] else cut[1] + side * Num(10) ** -40
                y = inf if Num(f(near)) > 0 else -inf
            ends.append((y, inside and not _infinite(y)))
        (p, has_p), (q, has_q) = ends
        if _infinite(p) > 0 or _infinite(q) < 0 or not (_infinite(p) or _infinite(q)) and p > q:
            (p, has_p), (q, has_q) = (q, has_q), (p, has_p)
        out = out | RealSet.interval(p, q, ("[" if has_p else "(") + ("]" if has_q else ")"))
    return out


def _sums(S, D):
    """All x + y with x in S and y in D."""
    out = RealSet()
    for a, b in _ends(S):
        for c, d in _ends(D):
            low = -inf if _infinite(a) or _infinite(c) else a + c
            high = inf if _infinite(b) or _infinite(d) else b + d
            out = out | RealSet.interval(low, high, ("(" if _infinite(low) else "[") + (")" if _infinite(high) else "]"))
    return out


def _convolved(f, S, breaks, g, D, more):
    """The density of the sum of two numbers with these densities."""
    ours = [x for pair in _ends(S) for x in pair if not _infinite(x)] + list(breaks)
    theirs = [x for pair in _ends(D) for x in pair if not _infinite(x)] + list(more)

    def h(x):
        here = S
        moved = RealSet()
        for a, b in _ends(D):                             # the y with x - y in D
            moved = moved | RealSet.interval(-inf if _infinite(b) else x - b, inf if _infinite(a) else x - a)
        return _integrate(lambda y: _call(f, y) * _call(g, x - y), here & moved, tuple(breaks) + tuple(x - c for c in more), 28)
    return _of_numbers(h), _sums(S, D), tuple(sorted({a + b for a in ours for b in theirs}))


# ---- ready-made ones ----

def lebesgue_measure(on=None):
    """Lebesgue's measure, which is the length of a set.

    Parameters
    ----------
    on : RealSet, str or pair, optional
        Where it counts. All real numbers if you leave it out.

    Returns
    -------
    Measure
        The measure with density 1.

    See Also
    --------
    Measure : All that you can do with it.
    CantorSet : Sets that aren't made of finitely many intervals.
    lebesgue_integral : Integrals with it.

    Examples
    --------
    >>> length = lebesgue_measure()
    >>> length("[0, 1) | (3, 5]"), length(7), length.total()
    (Num('3'), Num('0'), inf)
    """
    return Measure(1, on)


def dirac_measure(x=0):
    """Dirac's measure, where the single point x has all of the weight.

    Parameters
    ----------
    x : number, optional
        The point.

    Returns
    -------
    Measure
        The measure of a set is 1 if x is in it, and 0 otherwise. An integral with it is the value at x.

    See Also
    --------
    FiniteMeasure.dirac : On finitely many points.

    Examples
    --------
    >>> dirac_measure(2)("[0, 2)"), dirac_measure(2)("[0, 2]")
    (Num('0'), Num('1'))
    >>> dirac_measure(3).integral(lambda x: x**2)
    Num('9')
    """
    return Measure(atoms={x: 1})


def counting_measure(points=None):
    """The counting measure: how many of some points are in a set.

    Parameters
    ----------
    points : list, optional
        The points. All whole numbers from 0 on if you leave it out.

    Returns
    -------
    Measure
        The measure. An integral with it is a sum.

    See Also
    --------
    nsum : Sums.
    SequenceSpace : L^p with this measure is the space l^p.

    Examples
    --------
    >>> counting_measure()("[2, 5]")
    Num('4')
    >>> counting_measure().integral(lambda n: 1/Num(2)**n)
    Num('2')
    """
    return Measure.discrete(lambda n: Num(1)) if points is None else Measure(atoms={x: 1 for x in points})


def cantor_measure():
    """Cantor's measure: a probability with no density, in which no single point has a weight.

    All of it is on Cantor's set, which has length 0. Each half of the set has half of it, each quarter a quarter,
    and so on.

    Returns
    -------
    Measure
        The measure. Its cdf is Cantor's function, the devil's staircase.

    See Also
    --------
    CantorSet : The set.
    cantor_function : Its cdf.
    Measure.lebesgue_decomposition : Finds this kind of part.

    Examples
    --------
    >>> mu = cantor_measure()
    >>> mu("[0, 1/3]"), mu("(1/3, 2/3)"), mu.mean(), mu.variance()
    (Num('0.5'), Num('0'), Num('0.5'), Num('0.125'))
    >>> mu.is_singular(), mu.atoms
    (True, {})
    """
    return Measure._of(cantor=[(Num(1), Num(0), Num(1), RealSet.interval(-inf, inf))])


def gaussian_measure(mean=0, sd=1):
    """The normal distribution as a measure.

    Parameters
    ----------
    mean, sd : number, optional
        The mean and the standard deviation.

    Returns
    -------
    Measure
        A probability measure.

    Raises
    ------
    ValueError
        If sd isn't above 0.

    See Also
    --------
    normal_pdf, normal_cdf : Its density and cdf as functions.

    Examples
    --------
    >>> gaussian_measure()("[-1, 1]")
    Num('0.682689492137086')
    >>> gaussian_measure(2, 3).variance()
    Num('9')
    >>> total = gaussian_measure(2, 3).convolve(gaussian_measure(1, 4))      # the sum of two such numbers
    >>> abs(total.density(4) - gaussian_measure(3, 5).density(4)) < Num("1e-20")
    True
    """
    mean, sd = _real(mean, "the mean"), _real(sd, "sd")
    if sd <= 0:
        raise ValueError("sd must be above 0")
    front = 1 / (sd * sqrt(2 * pi()))
    if mean == 0 and sd == 1:
        return Measure(lambda x: exp(-x ** 2 / 2) / sqrt(2 * pi()), breaks=[0])
    return Measure(lambda x: front * exp(-((x - mean) / sd) ** 2 / 2), breaks=[mean])


def stieltjes_measure(F, on=None, jumps=()):
    """The Lebesgue-Stieltjes measure of a function: from a to b it's F(b) - F(a).

    Parameters
    ----------
    F : function
        A function that goes up, or the difference of two of those. It needs a derivative except at the jumps.
    on : RealSet, str or pair, optional
        Where it counts. All real numbers if you leave it out.
    jumps : list, optional
        The places where F jumps. The jump there is the weight of that point.

    Returns
    -------
    Measure
        The measure. Its integral of f is the Stieltjes integral of f dF.

    See Also
    --------
    Measure.cdf : The other way.
    piecewise : Makes functions that jump.

    Examples
    --------
    >>> mu = stieltjes_measure(lambda x: x**3, "[0, 2]")
    >>> mu
    <measure: density 3*x**2 on [0, 2]>
    >>> mu("(1, 2]")
    Num('7')
    >>> F = piecewise((lambda x: x, (None, 1)), (lambda x: x + 5, (1, None)))
    >>> stieltjes_measure(F, "[0, 2]", jumps=[1]).integral(lambda x: x**2)
    Num('7.66666666666667')
    """
    from ..calculus.derivatives import derivative
    S, atoms = _as_set(on), {}
    for x in jumps:
        x = _real(x, "a jump")
        if x in S:
            old = Num.precision
            Num.precision = old + 60
            try:
                step = Num(10) ** -(old + 10)
                gap = Num(F(x + step)) - Num(F(x - step))
            finally:
                Num.precision = old
            atoms[x] = _rounded(gap, old - 2)
    return Measure(derivative(F), S, atoms, jumps)


class ProductMeasure:
    """The product of measures on the real numbers: area, volume, and two or more independent random numbers.

    Parameters
    ----------
    *measures : Measure
        The measures, one for each variable.

    See Also
    --------
    FiniteMeasure.product : On finitely many points.
    integral : Areas and volumes with other limits.

    Examples
    --------
    >>> area = ProductMeasure(lebesgue_measure(), lebesgue_measure())
    >>> area("[0, 2]", "[0, 3]")
    Num('6')
    >>> square = ProductMeasure(lebesgue_measure("[0, 1]"), lebesgue_measure("[0, 1]"))
    >>> square.integral(lambda x, y: x*y**2)
    Num('0.166666666667')

    A normal random number and one from 0 to 1:

    >>> ProductMeasure(gaussian_measure(), lebesgue_measure("[0, 1]")).integral(lambda x, y: x**2*y)
    Num('0.5')
    """

    def __init__(self, *measures):
        if not measures or not all(isinstance(m, Measure) for m in measures):
            raise TypeError("this needs measures, like ProductMeasure(lebesgue_measure(), gaussian_measure())")
        self.measures = measures

    def __repr__(self):
        return f"ProductMeasure({', '.join(map(repr, self.measures))})"

    def measure(self, *sets):
        """The measure of a box, with one set for each variable. mu(A, B) is the same."""
        if len(sets) != len(self.measures):
            raise ValueError(f"this needs {len(self.measures)} sets")
        sizes = [m(S) for m, S in zip(self.measures, sets)]
        if any(not _is_unbounded(s) and not s for s in sizes):
            return Num(0)                               # also 0 times inf
        out = Num(1)
        for s in sizes:
            out = inf if _is_unbounded(s) or _is_unbounded(out) else out * s
        return out

    __call__ = measure

    def integral(self, f, order=None, precision=12):
        """The integral of a function of all variables. order has the numbers of the variables, the innermost first.
        Without it, the last variable is innermost."""
        n = len(self.measures)
        order = list(range(n))[::-1] if order is None else list(order)
        if sorted(order) != list(range(n)):
            raise ValueError(f"the order must have each of 0 to {n - 1} once")

        def over(left, known):
            if not left:
                return f(*[known[k] for k in range(n)])
            k = left[-1]
            return self.measures[k]._add_up(_of_numbers(lambda x: over(left[:-1], {**known, k: x})), _as_set(None), precision + 10 * len(known), False)
        return _rounded(over(order, {}), precision)
