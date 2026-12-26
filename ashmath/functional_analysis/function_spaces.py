"""Spaces of functions of a real variable: L^p, C^k, Holder, Sobolev, bounded variation, Lorentz, Orlicz and Schwartz."""

from ..calculus.derivatives import derivative
from ..calculus.series import _infinite, inf
from ..core.functions import pi, sqrt
from ..core.num import Num
from ..core.precision import _round_to
from ..measure_theory.integrating import (
    _as_set, _ends, _integrate, _is_unbounded, _largest, _of_numbers, _real, _rounded)
from ..measure_theory.lebesgue import _with_corners, distribution_function
from ..measure_theory.measures import Measure
from .spaces import _conjugate_exponent, _exponent, _value, InnerProductSpace, NormedSpace

__all__ = ["LebesgueSpace", "ContinuousFunctions", "HolderSpace", "SobolevSpace", "BoundedVariation", "LorentzSpace",
           "OrliczSpace", "SchwartzSpace"]


def _where_text(S):
    text = str(S)
    return "the real line" if text == "(-inf, inf)" else text


def _slopes(f, k):
    """f and its first k derivatives."""
    out = [f if callable(f) else (lambda x: Num(f))]
    for _ in range(k):
        out.append(derivative(out[-1]) if callable(f) else (lambda x: Num(0)))
    return out


def _top(f, S, breaks=()):
    """The supremum of |f| over a set, with its single points."""
    top = _largest(lambda x: abs(_value(f, x)), S, breaks)
    if _is_unbounded(top):
        return inf
    ends = [a[1] for a, b in S._pairs() if not a[0] and not a[2]] + [b[1] for a, b in S._pairs() if not b[0] and b[2]]
    return max([top] + [abs(_value(f, x)) for x in ends])


class LebesgueSpace(InnerProductSpace):
    """The functions whose p-th power has a finite integral, L^p.

    Parameters
    ----------
    p : number or inf, optional
        2 gives the Hilbert space L^2. inf gives the functions that are bounded, except on a set of measure 0.
    on : RealSet, str or pair, optional
        Where the functions live.
    measure : Measure, optional
        Another measure. The length if you leave it out.
    breaks : list, optional
        Places where the functions jump, have a corner or blow up.

    Raises
    ------
    ValueError
        If p is 0 or less.

    See Also
    --------
    SequenceSpace : The same for sequences.
    SobolevSpace : With derivatives.
    lebesgue_integral : The integral.
    norm_inequality : Holder, Minkowski and so on, for your functions.

    Notes
    -----
    ``f in X`` says if the norm is finite. For this it finds how fast f grows at the ends and at the breaks, and with functions
    that go up and down wildly there it can be wrong. Norms have 15 digits. For p below 1 this isn't a norm, since a sum
    can be larger than its parts together.

    Examples
    --------
    >>> X = LebesgueSpace(2, "[0, 1]")
    >>> X.norm(lambda x: x)**2 - Num(1)/3 < Num("1e-14")
    True
    >>> f = lambda x: x**Num("-0.5")
    >>> [f in LebesgueSpace(p, "(0, 1]") for p in (1, 1.9, 2)]
    [True, True, False]
    >>> X.inner(sin, cos)
    Num('0.354036709136786')
    >>> LebesgueSpace(4).dual(), LebesgueSpace(1).dual()
    (<L^1.3333333333333333333333333333333333333333333333333 on [0, 1]>, <L^inf on [0, 1]>)

    With another measure:

    >>> H = LebesgueSpace(2, measure=gaussian_measure())
    >>> H.gram_schmidt([lambda x: 1, lambda x: x, lambda x: x**2], normalize=False)      # Hermite's polynomials
    [lambda x: 1, lambda x: x, lambda x: x**2 - 1]
    """

    def __init__(self, p=2, on=None, measure=None, breaks=()):
        self.p, self.breaks = _exponent(p), tuple(breaks)
        if measure is None:
            self.set = _as_set("[0, 1]" if on is None else on)
            self.measure = Measure(1, self.set)
            where = _where_text(self.set)
        else:
            self.set = _as_set(on)
            self.measure = measure if on is None else measure.restrict(self.set)
            where = repr(measure)[1:-1] + ("" if on is None else f" on {self.set}")
        self.name = f"L^{self.p} on {where}"
        finite = self.p is not inf
        self._is_hilbert = finite and self.p == 2
        self._is_reflexive = finite and self.p > 1
        self._is_separable = finite
        self._is_banach = not finite or self.p >= 1

    def norm(self, f):
        """The size of f. It's inf if f isn't in the space."""
        try:
            return self.measure.norm(lambda x: _value(f, x), self.p, self.breaks)
        except ArithmeticError:                           # |f| has a corner where f goes through 0
            corners = _with_corners(lambda x: _value(f, x), self.set, self.measure, self.breaks)
            if len(corners) == len(self.breaks):
                raise
            return self.measure.norm(lambda x: _value(f, x), self.p, corners)

    def inner(self, f, g):
        """The integral of conjugate(f)*g, for L^2."""
        if not self._is_hilbert:
            raise ValueError("only L^2 has an inner product")
        return self.measure.inner(lambda x: f(x) if callable(f) else Num(f), lambda x: g(x) if callable(g) else Num(g),
                                  self.breaks)

    def pairing(self, f, g):
        """The integral of f*g: what g in the dual space does to f."""
        def product(x):
            return _value(f, x) * _value(g, x)
        try:
            return self.measure.integral(product, breaks=self.breaks)
        except ArithmeticError:                           # a corner where one of them goes through 0
            corners = _with_corners(lambda x: _value(f, x), self.set, self.measure, self.breaks)
            return self.measure.integral(product, breaks=_with_corners(lambda x: _value(g, x), self.set, self.measure, corners))

    def dual(self):
        """The space of all bounded linear functions on it: L^q with 1/p + 1/q = 1. For L^inf it's larger than L^1, so this
        gives its name. For p below 1 only 0 is left."""
        if self.p is inf:
            return "the finitely additive signed measures that are 0 on null sets"
        if self.p < 1:
            return "only 0"
        new = LebesgueSpace(_conjugate_exponent(self.p), self.set, breaks=self.breaks)
        new.measure = self.measure
        new.name = f"L^{new.p}{self.name[self.name.index(' on '):]}"
        return new

    def norming_function(self, f):
        """The g in the dual space with norm 1 for which the integral of f*g is the norm of f."""
        if self.p is inf or self.p < 1:
            raise ValueError("this needs p from 1 on, and not inf")
        size = self.norm(f)
        if _is_unbounded(size) or not size:
            raise ValueError("this needs a function that isn't 0, with a finite norm")

        def g(x):
            v = _value(f, x)
            return v.conjugate() * abs(v) ** (self.p - 2) / size ** (self.p - 1) if v else Num(0)
        return g


class ContinuousFunctions(NormedSpace):
    """The functions with continuous derivatives up to some order, C^k.

    Parameters
    ----------
    on : RealSet, str or pair, optional
        Where the functions live.
    order : int, optional
        How many derivatives. 0 for all continuous functions, with the largest value of ``|f|`` as the norm.

    See Also
    --------
    LebesgueSpace : With p = inf it has the same norm.
    HolderSpace : Between two orders.
    essential_supremum, proven_maximum : Largest values.

    Notes
    -----
    The norm of C^k is the sum of the largest values of ``|f|``, ``|f'|`` and so on. It doesn't check that f is
    continuous.

    Examples
    --------
    >>> C = ContinuousFunctions("[0, 1]")
    >>> C.norm(lambda x: x*(1 - x)), C.distance(lambda x: x, lambda x: x**2)
    (Num('0.25'), Num('0.25'))
    >>> ContinuousFunctions("[0, 1]", 1).norm(lambda x: x**2)
    Num('3')
    >>> C.dual()
    'the signed measures on [0, 1]'
    """

    _is_reflexive = False

    def __init__(self, on="[0, 1]", order=0):
        self.set, self.order = _as_set(on), order
        if not isinstance(order, int) or order < 0:
            raise ValueError("the order must be a whole number, 0 or more")
        self.name = f"C{f'^{order}' if order else ''} on {_where_text(self.set)}"
        self._is_separable = self.set.is_compact()

    def norm(self, f):
        """The sum of the largest values of f and its derivatives."""
        total = Num(0)
        for g in _slopes(f, self.order):
            top = _top(g, self.set)
            if _is_unbounded(top):
                return inf
            total += top
        return total

    def dual(self):
        """For C on a closed and bounded set, the signed measures, by the theorem of Riesz and Markov."""
        if self.order or not self.set.is_compact():
            return super().dual()
        return f"the signed measures on {self.set}"

    def pairing(self, f, measure):
        """The integral of f in a measure: what this measure does to f."""
        return measure.integral(f, self.set)

    def modulus_of_continuity(self, f, step):
        """The largest ``|f(x) - f(y)|`` for x and y no more than step apart, to about 8 digits."""
        step = _real(step, "the step")
        return _pairs_top(f, self.set, lambda gap, d: gap, step)


def _pairs_top(f, S, ratio, step=None):
    """The largest ratio(|f(x) - f(y)|, |x - y|) for pairs of points in each interval of S."""
    best = Num(0)
    old = Num.precision
    for a, b in _ends(S):
        if _infinite(a) or _infinite(b):
            raise ValueError("this needs a set that doesn't go on forever")
        most = b - a if step is None else min(step, b - a)
        Num.precision = 30
        try:
            def at(x, d):
                x, d = min(max(x, a), b), min(max(d, Num("1e-9") * most), most)
                y = min(x + d, b)
                return ratio(abs(_value(f, y) - _value(f, x)), y - x) if y > x else Num(0)
            n = 40
            spots = [(a + (b - a) * i / n, most * (Num(j) / n) ** 3) for i in range(n) for j in range(1, n + 1)]
            values = sorted(((at(x, d), x, d) for x, d in spots), key=lambda t: -t[0])[:6]
            for value, x, d in values:                    # climb from the best ones
                wide, deep = (b - a) / n, d / 4
                while wide > Num("1e-11") * (b - a):
                    options = [(at(x + i * wide, d + j * deep), x + i * wide, d + j * deep)
                               for i in (-1, 0, 1) for j in (-1, 0, 1)]
                    top = max(options, key=lambda t: t[0])
                    if top[0] > value:
                        value, x, d = top[0], min(max(top[1], a), b), min(max(top[2], Num("1e-9") * most), most)
                    else:
                        wide, deep = wide / 2, deep / 2
                best = max(best, value)
        finally:
            Num.precision = old
    return _rounded(best, 8)


class HolderSpace(NormedSpace):
    """The functions with ``|f(x) - f(y)| <= C*|x - y|**alpha``, C^(0, alpha).

    Parameters
    ----------
    alpha : number
        From 0 to 1, but not 0. With 1 these are the Lipschitz functions.
    on : RealSet, str or pair, optional
        Where the functions live. It must be bounded.

    Raises
    ------
    ValueError
        If alpha isn't above 0 and at most 1.

    See Also
    --------
    ContinuousFunctions : Without this condition.

    Notes
    -----
    The norm is the largest value of ``|f|`` plus the smallest C, which is seminorm(f). It comes from a search over pairs of
    points, and has about 8 digits.

    Examples
    --------
    >>> HolderSpace(0.5, "[0, 1]").seminorm(sqrt)
    Num('1')
    >>> HolderSpace(1, "[0, 2]").seminorm(lambda x: x**2)
    Num('4')
    >>> sqrt in HolderSpace(0.5), sqrt in HolderSpace(0.7)
    (True, False)
    """

    _is_reflexive = False
    _is_separable = False

    def __init__(self, alpha, on="[0, 1]"):
        self.alpha, self.set = _real(alpha, "alpha"), _as_set(on)
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha must be above 0, and 1 at most")
        self.name = f"C^(0, {self.alpha}) on {self.set}"

    def seminorm(self, f):
        """The smallest C, or inf if there is none."""
        value = _pairs_top(f, self.set, lambda gap, d: gap / d ** self.alpha)
        for a, b in _ends(self.set):                      # does it keep growing close to a point?
            for x, side in ((a, 1), (b, -1)):
                near = [abs(_value(f, x + side * Num(10) ** -k) - _value(f, x)) * Num(10) ** (k * self.alpha) for k in (12, 18, 24)]
                if near[2] > 1.05 * near[1] > 1.1 * near[0] and near[2] > value:
                    return inf
        return value

    def norm(self, f):
        """The largest value of ``|f|`` plus the smallest C."""
        size = self.seminorm(f)
        top = _top(f, self.set)
        return inf if _is_unbounded(size) or _is_unbounded(top) else top + size


class SobolevSpace(InnerProductSpace):
    """The functions with k derivatives in L^p, W^(k, p). With p = 2 it's the Hilbert space H^k.

    Parameters
    ----------
    k : number, optional
        How many derivatives. On the whole line with p = 2 it can be any real number, also a fraction or below 0.
    p : number or inf, optional
        The power.
    on : RealSet, str or pair, optional
        Where the functions live.
    breaks : list, optional
        Places where the functions have a corner.

    Raises
    ------
    ValueError
        If k isn't a whole number and the space isn't H^k of the whole line.

    See Also
    --------
    LebesgueSpace : Without derivatives.
    lax_milgram : Solves differential equations in such a space.
    norm_inequality : Poincare's and Sobolev's inequalities.

    Notes
    -----
    The p-th power of the norm is the sum of the integrals of ``|f|**p``, ``|f'|**p`` up to the k-th derivative. If k isn't
    a whole number, the square of the norm is the integral of ``(1 + w**2)**k * |F(w)|**2`` over 2*pi, where F is the Fourier
    transform of f. For k = 1 both are the same.

    Examples
    --------
    >>> H = SobolevSpace(1, on="[0, 1]")
    >>> H.norm(lambda x: x)**2 - Num(4)/3 < Num("1e-14")
    True
    >>> H.inner(sin, sin)
    Num('1')
    >>> SobolevSpace(0.5, on="(-inf, inf)").inner(lambda x: exp(-x**2/2), lambda x: exp(-x**2/2))
    Num('2.12755954699284')
    >>> SobolevSpace(1, 2).embedding(3)       # in 3 dimensions, one derivative in L^2 puts f in L^6
    ('L^q', Num('6'))
    """

    def __init__(self, k=1, p=2, on="[0, 1]", breaks=()):
        self.k, self.p, self.set, self.breaks = _real(k, "k"), _exponent(p), _as_set(on), tuple(breaks)
        self._is_hilbert = self.p is not inf and self.p == 2
        self._by_fourier = not (self.k.is_integer() and self.k >= 0)
        if self._by_fourier and not (self._is_hilbert and str(self.set) == "(-inf, inf)"):
            raise ValueError("k must be a whole number, 0 or more, except for p = 2 on the whole line")
        self.name = (f"H^{self.k}" if self._is_hilbert else f"W^({self.k}, {self.p})") + f" on {_where_text(self.set)}"
        self._is_reflexive = self.p is not inf and self.p > 1
        self._is_separable = self.p is not inf
        self._is_banach = self.p is inf or self.p >= 1

    def _transforms(self, f, g):
        from ..transforms.integral_transforms import fourier_transform
        F = fourier_transform(f)
        G = F if g is f else fourier_transform(g)
        return F, G

    def inner(self, f, g):
        """The sum of the inner products of f and g, f' and g', and so on, for p = 2."""
        if not self._is_hilbert:
            raise ValueError("only p = 2 has an inner product")
        if self._by_fourier:
            F, G = self._transforms(f, g)
            return _rounded(_integrate(lambda w: (1 + w * w) ** self.k * Num(F(w)).conjugate() * G(w), self.set, (0,), 15)
                            / (2 * pi()))
        space = LebesgueSpace(2, self.set, breaks=self.breaks)
        total = Num(0)
        for a, b in zip(_slopes(f, int(self.k)), _slopes(g, int(self.k))):
            part = space.inner(a, b)
            if _is_unbounded(part):
                return inf
            total += part
        return _rounded(total)

    def norm(self, f):
        """The size of f and its derivatives. It's inf if f isn't in the space."""
        if self._by_fourier:
            return sqrt(self.inner(f, f).real)
        space = LebesgueSpace(self.p, self.set, breaks=self.breaks)
        sizes = [space.norm(g) for g in _slopes(f, int(self.k))]
        if any(_is_unbounded(s) for s in sizes):
            return inf
        if self.p is inf:
            return max(sizes)
        return _rounded(sum((s ** self.p for s in sizes), Num(0)) ** (1 / self.p))

    def seminorm(self, f):
        """The size of only the k-th derivative in L^p."""
        if self._by_fourier:
            raise ValueError("this needs a whole number k")
        return LebesgueSpace(self.p, self.set, breaks=self.breaks).norm(_slopes(f, int(self.k))[-1])

    def embedding(self, dimension=1):
        """What Sobolev's theorem says about functions of this many variables with these derivatives: ("L^q", q) for the
        largest q, ("L^q", inf) if it's every q but not inf itself, or ("C^m", (m, alpha)) if they have m continuous
        derivatives and the last one is Holder with alpha. An alpha of 1 stands for any below 1."""
        n = Num(dimension)
        if self.p is inf:
            return "C^m", (int(self.k) - 1, Num(1))
        gap = self.k - n / self.p                         # how much smoothness is left
        if gap < 0:
            return "L^q", n * self.p / (n - self.k * self.p)
        if not gap:
            return "L^q", inf
        m = int(gap) - (1 if gap.is_integer() else 0)
        return "C^m", (m, gap - m)

    def dual(self):
        """For p = 2 on the whole line it's H^(-k), with the integral of f*g as the pairing."""
        if self._is_hilbert and str(self.set) == "(-inf, inf)":
            return SobolevSpace(-self.k, 2, self.set)
        return super().dual() if self._is_hilbert else NormedSpace.dual(self)


class BoundedVariation(NormedSpace):
    """The functions that go up and down only a finite way in all, BV.

    Parameters
    ----------
    on : RealSet, str or pair, optional
        Where the functions live.
    jumps : list, optional
        The places where the functions jump.

    See Also
    --------
    stieltjes_measure : The derivative of such a function is a signed measure.
    SobolevSpace : W^(1, 1), without jumps.

    Notes
    -----
    The norm is the integral of ``|f|`` plus the variation, which is the integral of ``|f'|`` plus the sizes of all jumps.

    Examples
    --------
    >>> X = BoundedVariation((0, 2*pi()))
    >>> X.variation(sin)
    Num('4')
    >>> step = piecewise((0, (None, 1)), (1, (1, None)))
    >>> BoundedVariation("[0, 3]", jumps=[1]).norm(step)
    Num('3')
    """

    _is_reflexive = False
    _is_separable = False

    def __init__(self, on="[0, 1]", jumps=()):
        self.set, self.jumps = _as_set(on), tuple(jumps)
        self.name = f"BV on {_where_text(self.set)}"

    def variation(self, f):
        """How far f goes up and down in all."""
        from ..measure_theory.measures import stieltjes_measure
        if not callable(f):
            return Num(0)
        mu = stieltjes_measure(f, self.set.interior(), self.jumps)
        return _rounded(mu.total_variation())

    def norm(self, f):
        """The integral of ``|f|`` plus the variation."""
        size, way = LebesgueSpace(1, self.set, breaks=self.jumps).norm(f), self.variation(f)
        return inf if _is_unbounded(size) or _is_unbounded(way) else _rounded(size + way)


class LorentzSpace(NormedSpace):
    """The space L^(p, q), which is finer than L^p. With q = inf it's weak L^p.

    Parameters
    ----------
    p : number
        The power, as in L^p.
    q : number or inf, optional
        With q = p it's L^p itself. A larger q gives a larger space.
    on : RealSet, str or pair, optional
        Where the functions live.

    See Also
    --------
    LebesgueSpace : L^p.
    distribution_function : What the norm is made of.

    Notes
    -----
    With d(t) as the length of the set where ``|f| > t``, the norm is the largest ``t*d(t)**(1/p)`` for q = inf, and otherwise
    ``(p * integral of t**(q - 1) * d(t)**(q/p) from 0 to inf)**(1/q)``. That isn't quite a norm, since a sum can be larger than
    its parts together, but there is one that is never more than some fixed factor away if p is above 1. It has about 8
    digits.

    Examples
    --------
    >>> f = lambda x: 1/x                         # not in L^1, but almost
    >>> LorentzSpace(1, inf, "(0, 1]").norm(f), LebesgueSpace(1, "(0, 1]").norm(f)
    (Num('1'), inf)
    >>> LorentzSpace(2, 2).norm(lambda x: x), LebesgueSpace(2).norm(lambda x: x)
    (Num('0.57735027'), Num('0.577350269189626'))
    """

    def __init__(self, p, q=inf, on="[0, 1]"):
        self.p, self.q, self.set = _exponent(p), _exponent(q), _as_set(on)
        if self.p is inf:
            raise ValueError("p must be a number. L^inf is LebesgueSpace(inf)")
        self.name = f"L^({self.p}, {self.q}) on {_where_text(self.set)}"
        self._is_reflexive = self.p > 1 and self.q is not inf and self.q > 1
        self._is_separable = self.q is not inf
        self._is_banach = self.p > 1

    def norm(self, f):
        """The size of f. It's inf if f isn't in the space."""
        def size(t):
            return distribution_function(lambda x: _value(f, x), t, self.set)
        if self.q is inf:
            best = Num(0)
            for k in range(-60, 61):
                t = Num(2) ** (Num(k) / 2)
                d = size(t)
                if _is_unbounded(d):
                    return inf
                best = max(best, t * d ** (1 / self.p))
            if t * d ** (1 / self.p) == best and best and t * d ** (1 / self.p) > \
                    1.01 * (t / 1024) * size(t / 1024) ** (1 / self.p):
                return inf                                # still growing at t = 2**30
            around = max((Num(2) ** (Num(k) / 2) for k in range(-60, 61)), key=lambda t: t * size(t) ** (1 / self.p))
            low, high = around / 2, around * 2
            for _ in range(60):
                a, b = low + (high - low) / 3, high - (high - low) / 3
                u, v = a * size(a) ** (1 / self.p), b * size(b) ** (1 / self.p)
                best = max(best, u, v)
                low, high = (a, high) if u < v else (low, b)
            return _rounded(best, 8)
        top = _top(f, self.set)
        S = _as_set("(0, inf)") if _is_unbounded(top) else _as_set((Num(0), top))
        value = _integrate(_of_numbers(lambda t: t ** (self.q - 1) * size(t) ** (self.q / self.p)), S, (), 9, True)
        return value if _is_unbounded(value) else _round_to((self.p * value) ** (1 / self.q), Num(1) * value ** (1 / self.q), 9)


class OrliczSpace(NormedSpace):
    """The functions f for which ``phi(|f|/k)`` has a finite integral for some k.

    Parameters
    ----------
    phi : function
        A convex function that is 0 at 0 and goes up to inf.
    on : RealSet, str or pair, optional
        Where the functions live.
    breaks : list, optional
        Places where the functions jump, have a corner or blow up.

    See Also
    --------
    LebesgueSpace : With phi(t) = t**p.

    Notes
    -----
    The norm is that of Luxemburg: the smallest k for which the integral of ``phi(|f|/k)`` is 1 at most.

    Examples
    --------
    >>> OrliczSpace(lambda t: t**3).norm(lambda x: x), LebesgueSpace(3).norm(lambda x: x)
    (Num('0.62996052494744'), Num('0.629960524947437'))
    >>> OrliczSpace(lambda t: exp(t) - 1).norm(lambda x: x)
    Num('0.79590509463183')
    """

    def __init__(self, phi, on="[0, 1]", breaks=()):
        self.phi, self.set, self.breaks = phi, _as_set(on), tuple(breaks)
        if Num(phi(Num(0))):
            raise ValueError("phi must be 0 at 0")
        self.name = f"an Orlicz space on {_where_text(self.set)}"

    def norm(self, f):
        """The smallest k for which the integral of ``phi(|f|/k)`` is 1 at most. It's inf if there is none."""
        flat = not callable(f)
        size = _top(f, self.set, self.breaks)
        if not _is_unbounded(size) and not size:
            return Num(0)

        def whole(k):
            if flat:
                length = self.set.length()
                return inf if _is_unbounded(length) else length * self.phi(abs(Num(f)) / k)
            return _integrate(lambda x: self.phi(abs(_value(f, x)) / k), self.set, self.breaks, 16, True)

        def fits(k):
            value = whole(k)
            return not _is_unbounded(value) and value <= 1
        low, high = Num(1), Num(1)
        while not fits(high):
            low, high = high, high * 2
            if high > 2 ** 60:
                return inf
        while low == high or fits(low):
            low, high = low / 2, low
        for _ in range(4 * (Num.precision if flat else 15)):
            middle = (low + high) / 2
            low, high = (low, middle) if fits(middle) else (middle, high)
        return _rounded(high, Num.precision - 1 if flat else 14)


class SchwartzSpace:
    """The functions that go to 0 faster than any power at both ends, together with all their derivatives.

    It has no norm, but endlessly many seminorms.

    See Also
    --------
    fourier_transform : Takes this space to itself.
    SobolevSpace : Spaces with a norm.

    Examples
    --------
    >>> S = SchwartzSpace()
    >>> S.seminorm(lambda x: exp(-x**2/2), 1, 0) == exp(-Num(1)/2)
    True
    >>> (lambda x: exp(-x**2)) in S, (lambda x: 1/(1 + x**2)) in S
    (True, False)
    """

    def __repr__(self):
        return "<the Schwartz space of the real line>"

    def seminorm(self, f, power, order):
        """The largest value of ``|x**power * f^(order)(x)|``."""
        g = _slopes(f, order)[-1]
        return _top(lambda x: x ** power * g(x) if power else g(x), _as_set(None))

    def distance(self, f, g, terms=4):
        """The usual metric: the sum of s/(1 + s)/2**(a + b) over the seminorms s of f - g, for powers a and orders b. This
        adds up those with a and b below terms."""
        h = lambda x: _value(f, x) - _value(g, x)                                 # noqa: E731
        total = Num(0)
        for a in range(terms):
            for b in range(terms):
                s = self.seminorm(h, a, b)
                total += (Num(1) if _is_unbounded(s) else s / (1 + s)) / 2 ** (a + b)
        return total

    def __contains__(self, f):
        # As far as one can see: up to the power 12 and the second derivative.
        return all(not _is_unbounded(self.seminorm(f, 12, order)) for order in range(3))
