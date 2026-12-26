"""The inequalities of analysis, for functions and sequences that you give."""

from ..calculus.derivatives import derivative
from ..calculus.series import _infinite, inf, nsum
from ..core.functions import cosh, exp, pi, sinh, sqrt
from ..core.num import Num
from ..measure_theory.integrating import (
    _as_set, _ends, _integrate, _is_unbounded, _of_numbers, _real, _rounded)
from ..measure_theory.lebesgue import distribution_function
from ..measure_theory.measures import Measure
from .function_spaces import LebesgueSpace
from .sequence_spaces import SequenceSpace
from .spaces import _conjugate_exponent, _exponent, _value

__all__ = ["norm_inequality", "NormInequality"]


class NormInequality:
    """Both sides of an inequality, as norm_inequality() gives them.

    Parameters
    ----------
    name : str
        Its name.
    left, right : Num
        The two sides. left is never larger.
    formula : str
        What it says.

    See Also
    --------
    norm_inequality : Makes one from your functions.

    Examples
    --------
    >>> both = norm_inequality("cauchy-schwarz", [1, 2, 3], [4, 5, 6])
    >>> both
    <cauchy-schwarz: 32 <= 32.832910319>
    >>> both.left, both.holds, both.formula
    (Num('32'), True, '|<f, g>| <= |f|_2 * |g|_2')
    """

    def __init__(self, name, left, right, formula):
        self.name, self.left, self.right, self.formula = name, left, right, formula

    def __repr__(self):
        def short(v):
            return str(v) if _is_unbounded(v) else str(_rounded(v, 11))
        return f"<{self.name}: {short(self.left)} <= {short(self.right)}>"

    @property
    def holds(self):
        """Is left at most right, up to rounding errors?"""
        if _is_unbounded(self.right):
            return True
        return not _is_unbounded(self.left) and self.left <= self.right + Num("1e-12") * (1 + abs(self.right))

    @property
    def is_equality(self):
        """Are both sides the same, up to rounding errors?"""
        if _is_unbounded(self.left) or _is_unbounded(self.right):
            return _is_unbounded(self.left) and _is_unbounded(self.right)
        return abs(self.left - self.right) <= Num("1e-12") * (1 + abs(self.right))

    @property
    def ratio(self):
        """left/right. The closer to 1, the less room there is."""
        if _is_unbounded(self.right):
            return Num(0)
        return self.left / self.right if self.right else Num(1)


def _times(a, b):
    """The product of two sizes, one of which can be inf. 0 times inf is 0."""
    if _is_unbounded(a) or _is_unbounded(b):
        return Num(0) if not (_is_unbounded(a) or a) or not (_is_unbounded(b) or b) else inf
    return a * b


def _power(a, p):
    return a if _is_unbounded(a) else a ** p


class _Case:
    """The functions or sequences that were given, and their norms."""

    def __init__(self, f, g, p, q, on):
        self.f, self.g, self.on = f, g, on
        self.lists = isinstance(f, (list, tuple)) or on == "sequences"
        self.p, self.q = _exponent(p), None if q is None else _exponent(q)

    def need_g(self, what="g"):
        if self.g is None:
            raise ValueError(f"this inequality needs {what} too")

    def space(self, p):
        return SequenceSpace(p) if self.lists else LebesgueSpace(p, self.on)

    def norm(self, f, p):
        return self.space(p).norm(f)

    def interval(self):
        ends = list(_ends(_as_set("[0, 1]" if self.on is None else self.on)))
        if self.lists or len(ends) != 1:
            raise ValueError("this inequality is for functions on one interval")
        return ends[0]

    def product(self):
        if not self.lists:
            return lambda x: _value(self.f, x) * _value(self.g, x)
        if callable(self.f) and callable(self.g):
            return lambda n: self.f(n) * self.g(n)
        if callable(self.f) or callable(self.g):
            f, g = (self.f, self.g) if callable(self.f) else (self.g, self.f)
            return [Num(f(k + 1)) * c for k, c in enumerate(g)]
        return [Num(a) * b for a, b in zip(self.f, self.g)]

    def combined(self, sign=1):
        return self.space(2).combine([1, sign], [self.f, self.g])


def _from_zero_on(g, f=None):
    """The integral of g(x, F(x)) from 0 to inf, to about 8 digits, for a g that takes long. F(x) is the integral of f from
    0 to x. With x = exp(pi/2*sinh(u)) the trapezoidal rule needs few places."""
    from ..calculus.quadrature import gauss_quadrature
    step, whole, total, last = Num("0.08"), Num(0), Num(0), None
    for k in range(-44, 45):
        s = pi() / 2 * sinh(k * step)                     # x = exp(s)
        x = exp(s)
        if f is not None:
            if last is None:
                whole = f(x) * x
            else:
                whole += gauss_quadrature(lambda t: f(exp(t)) * exp(t), 16, lower=last, upper=s)
            last = s
        total += g(x, whole) * x * pi() / 2 * cosh(k * step) * step
    return total


def _holder(c):
    c.need_g()
    q = _conjugate_exponent(c.p)
    return c.norm(c.product(), 1), _times(c.norm(c.f, c.p), c.norm(c.g, q)), "|f*g|_1 <= |f|_p * |g|_q, 1/p + 1/q = 1"


def _cauchy(c):
    c.need_g()
    return abs(c.space(2).inner(c.f, c.g)), _times(c.norm(c.f, 2), c.norm(c.g, 2)), "|<f, g>| <= |f|_2 * |g|_2"


def _minkowski(c):
    c.need_g()
    a, b = c.norm(c.f, c.p), c.norm(c.g, c.p)
    return c.norm(c.combined(), c.p), inf if _is_unbounded(a) or _is_unbounded(b) else a + b, "|f + g|_p <= |f|_p + |g|_p"


def _clarkson(c):
    c.need_g()
    p = c.p
    if p is inf or p < 2:
        raise ValueError("this one needs p of 2 or more")
    left = (c.norm(c.combined(), p) / 2) ** p + (c.norm(c.combined(-1), p) / 2) ** p
    return left, (c.norm(c.f, p) ** p + c.norm(c.g, p) ** p) / 2, "|(f + g)/2|_p^p + |(f - g)/2|_p^p <= (|f|_p^p + |g|_p^p)/2"


def _interpolation(c):
    if c.q is None or c.p is inf or c.q is not inf and c.q <= c.p:
        raise ValueError("this one needs q above p")
    p, q = c.p, c.q
    r = 2 * p if q is inf else (p + q) / 2                # any r between them
    t = p / r if q is inf else (1 / r - 1 / q) / (1 / p - 1 / q)
    return c.norm(c.f, r), _times(_power(c.norm(c.f, p), t), _power(c.norm(c.f, q), 1 - t)), \
        f"|f|_r <= |f|_p^t * |f|_q^(1 - t), 1/r = t/p + (1 - t)/q, here r = {r}"


def _inclusion(c):
    if c.q is None or c.p is inf or c.q is not inf and c.q <= c.p:
        raise ValueError("this one needs q above p")
    if c.lists:
        return c.norm(c.f, c.q), c.norm(c.f, c.p), "|x|_q <= |x|_p for sequences and p < q"
    a, b = c.interval()
    if _infinite(a) or _infinite(b):
        raise ValueError("this one needs an interval that doesn't go on forever")
    front = (b - a) ** (1 / c.p - (0 if c.q is inf else 1 / c.q))
    return c.norm(c.f, c.p), _times(front, c.norm(c.f, c.q)), "|f|_p <= length^(1/p - 1/q) * |f|_q for p < q"


def _markov(c):
    c.need_g("the number t as g")
    t = _real(c.g, "t")
    if t <= 0:
        raise ValueError("t must be above 0")
    S = _as_set("[0, 1]" if c.on is None else c.on)
    if c.lists:
        raise ValueError("this one is for functions")
    size = c.norm(c.f, c.p)
    return distribution_function(lambda x: _value(c.f, x), t, S), _power(size, c.p) if _is_unbounded(size) else (size / t) ** c.p, \
        "length of {|f| > t} <= (|f|_p/t)^p"


def _jensen(c):
    c.need_g("a convex function as g")
    a, b = c.interval()
    if _infinite(a) or _infinite(b):
        raise ValueError("this one needs an interval that doesn't go on forever")
    S = _as_set((a, b))
    mean = _integrate(lambda x: _value(c.f, x), S) / (b - a)
    return Num(c.g(mean)), _integrate(lambda x: Num(c.g(_value(c.f, x))), S) / (b - a), "g(mean of f) <= mean of g(f), for convex g"


def _hardy(c):
    p = c.p
    if p is inf or p <= 1:
        raise ValueError("this one needs p above 1")
    front = p / (p - 1)
    if c.lists:
        if callable(c.f):
            raise ValueError("for sequences, this one needs a list")
        x = [abs(Num(v)) for v in c.f]
        sums = [sum(x[:k + 1], Num(0)) for k in range(len(x))]
        n = len(x)
        # After the end of the list the means are total/k.
        total = sum((s / (k + 1)) ** p for k, s in enumerate(sums)) + sums[-1] ** p * nsum(lambda k: 1 / Num(k) ** p, n + 1, inf)
        return total ** (1 / p), front * c.norm(x, p), "|means of x|_p <= p/(p - 1) * |x|_p"
    if c.on is None:
        c.on = "(0, inf)"
    a, b = c.interval()
    if _infinite(a) or a != 0:
        raise ValueError("this one needs an interval that starts at 0")
    below = Measure(lambda t: abs(_value(c.f, t)), (a, b))
    mean = _of_numbers(lambda x: below._cdf(x) / x if x else Num(0))
    if _infinite(b):
        left = _rounded(_power(_from_zero_on(lambda x, whole: abs(whole / x) ** p, lambda t: abs(_value(c.f, t))), 1 / p), 8)
    else:
        left = _power(_integrate(lambda x: mean(x) ** p, _as_set((a, b)), (), 10, True), 1 / p)
    return left, _times(front, c.norm(c.f, p)), "|F(x)/x|_p <= p/(p - 1) * |f|_p, F(x) = integral of |f| from 0 to x"


def _hilbert(c):
    c.need_g()
    if callable(c.f) or callable(c.g):
        raise ValueError("this one needs two lists")
    x, y = [Num(v) for v in c.f], [Num(v) for v in c.g]
    left = abs(sum((a * b / (m + n + 1) for m, a in enumerate(x) for n, b in enumerate(y)), Num(0)))
    return left, pi() * c.norm(x, 2) * c.norm(y, 2), "|sum of x_m*y_n/(m + n - 1)| <= pi * |x|_2 * |y|_2"


def _poincare(c):
    a, b = c.interval()
    S = _as_set((a, b))
    mean = _integrate(lambda x: _value(c.f, x), S) / (b - a)
    return c.norm(lambda x: _value(c.f, x) - mean, 2), (b - a) / pi() * c.norm(derivative(c.f), 2), \
        "|f - mean|_2 <= length/pi * |f'|_2"


def _friedrichs(c):
    a, b = c.interval()
    if any(abs(_value(c.f, x)) > Num("1e-12") for x in (a, b)):
        raise ValueError("this one needs a function that is 0 at both ends")
    return c.norm(c.f, 2), (b - a) / pi() * c.norm(derivative(c.f), 2), "|f|_2 <= length/pi * |f'|_2 if f is 0 at both ends"


def _agmon(c):
    if c.on is None:
        c.on = "(-inf, inf)"
    if str(_as_set(c.on)) != "(-inf, inf)":
        raise ValueError("this one is for the whole line")
    return c.norm(c.f, inf), sqrt(_times(c.norm(c.f, 2), c.norm(derivative(c.f), 2))), "|f|_inf <= sqrt(|f|_2 * |f'|_2)"


def _young(c):
    c.need_g()
    if c.on is None and not c.lists:
        c.on = "(-inf, inf)"
    q = Num(1) if c.q is None else c.q
    turned = (0 if c.p is inf else 1 / c.p) + (0 if q is inf else 1 / q) - 1
    if turned < 0:
        raise ValueError("this one needs 1/p + 1/q of 1 or more")
    r = 1 / turned if turned else inf
    text = "|f * g|_r <= |f|_p * |g|_q, 1/p + 1/q = 1 + 1/r, for convolutions"
    right = _times(c.norm(c.f, c.p), c.norm(c.g, q))
    if c.lists:
        if callable(c.f) or callable(c.g):
            raise ValueError("for sequences, this one needs two lists")
        f, g = [Num(v) for v in c.f], [Num(v) for v in c.g]
        both = [sum((f[i] * g[n - i] for i in range(len(f)) if 0 <= n - i < len(g)), Num(0)) for n in range(len(f) + len(g) - 1)]
        return c.norm(both, r), right, text
    S = _as_set(c.on)
    if str(S) != "(-inf, inf)":
        raise ValueError("this one is for the whole line")
    both = _of_numbers(lambda x: _integrate(lambda t: _value(c.f, t) * _value(c.g, x - t), S, (0, x), 20))
    if r is inf:
        return c.norm(both, inf), right, text
    left = _rounded(sum(_from_zero_on(lambda x, _, s=s: abs(both(s * x)) ** r) for s in (1, -1)), 8)
    return _power(left, 1 / r), right, text


def _hausdorff_young(c):
    from ..transforms.integral_transforms import fourier_transform
    if c.on is None:
        c.on = "(-inf, inf)"
    if str(_as_set(c.on)) != "(-inf, inf)" or c.p is inf or not 1 <= c.p <= 2:
        raise ValueError("this one is for the whole line and p from 1 to 2")
    q = _conjugate_exponent(c.p)
    F = fourier_transform(c.f)
    size = c.norm(F, q)
    # With w = 2*pi*k the constant is Beckner's, sqrt(p^(1/p)/q^(1/q)).
    if q is not inf:
        size = _times(size, (2 * pi()) ** (-1 / q))
    front = Num(1) if q is inf else sqrt(c.p ** (1 / c.p) / q ** (1 / q))
    return size, _times(front, c.norm(c.f, c.p)), "|F|_q/(2*pi)^(1/q) <= sqrt(p^(1/p)/q^(1/q)) * |f|_p for the Fourier transform F"


def _heisenberg(c):
    if c.on is None:
        c.on = "(-inf, inf)"
    if str(_as_set(c.on)) != "(-inf, inf)":
        raise ValueError("this one is for the whole line")
    size = c.norm(c.f, 2)
    return size ** 2 / 2, _times(c.norm(lambda x: x * _value(c.f, x), 2), c.norm(derivative(c.f), 2)), \
        "|f|_2^2/2 <= |x*f|_2 * |f'|_2"


_ALL = {"holder": _holder, "cauchy-schwarz": _cauchy, "minkowski": _minkowski, "clarkson": _clarkson,
        "interpolation": _interpolation, "inclusion": _inclusion, "markov": _markov, "jensen": _jensen, "hardy": _hardy,
        "hilbert": _hilbert, "poincare": _poincare, "friedrichs": _friedrichs, "agmon": _agmon, "young": _young,
        "hausdorff-young": _hausdorff_young, "heisenberg": _heisenberg}


def norm_inequality(name, f, g=None, p=2, q=None, on=None):
    """Both sides of a famous inequality, for functions or sequences that you give.

    Parameters
    ----------
    name : str
        One of these. The norms are those of L^p, or of l^p for lists.

        * "holder": ``|f*g|_1 <= |f|_p * |g|_q`` with 1/p + 1/q = 1
        * "cauchy-schwarz": ``|<f, g>| <= |f|_2 * |g|_2``
        * "minkowski": ``|f + g|_p <= |f|_p + |g|_p``
        * "clarkson": how round the unit ball of L^p is, for p from 2 on
        * "interpolation": a norm between two others, for p < q
        * "inclusion": which of L^p and L^q, or l^p and l^q, is larger, for p < q
        * "markov": how long ``|f|`` can be above a number, which is g. With p = 2 it's Chebyshev's
        * "jensen": ``g(mean of f) <= mean of g(f)`` for a convex function g
        * "hardy": for the means of f from 0 to x
        * "hilbert": for the matrix with 1/(m + n - 1)
        * "poincare", "friedrichs": f is at most as large as its slope
        * "agmon": the largest value of f from f and its slope in L^2
        * "young": for convolutions
        * "hausdorff-young": for Fourier transforms
        * "heisenberg": f and its Fourier transform can't both be narrow
    f, g : function, list or number
        The functions, or lists for sequences. Many of them only need f.
    p, q : number or inf, optional
        The powers.
    on : RealSet, str or pair, optional
        Where the functions live. "[0, 1]" if you leave it out, but for the last ones the whole line.

    Returns
    -------
    NormInequality
        With .left, .right, .holds, .is_equality, .ratio and .formula.

    Raises
    ------
    ValueError
        If there is no such inequality, or what you give doesn't fit.

    See Also
    --------
    LebesgueSpace, SequenceSpace : The norms.
    analysis_theorem : More theorems, in words.

    Examples
    --------
    >>> norm_inequality("holder", lambda x: x, exp, p=3)
    <holder: 1 <= 1.1043646235>
    >>> norm_inequality("poincare", lambda x: cos(pi()*x)).is_equality
    True
    >>> norm_inequality("heisenberg", lambda x: exp(-x**2/2)).is_equality        # only bell curves
    True
    >>> norm_inequality("hilbert", [1, 2, 3], [1, 1, 1])
    <hilbert: 6.35 <= 20.359847368>
    """
    key = str(name).lower().replace("ö", "o").replace("é", "e").replace(" ", "-")
    if key not in _ALL:
        raise ValueError(f"there is no inequality {name!r}. These are: {', '.join(_ALL)}")
    left, right, formula = _ALL[key](_Case(f, g, p, q, on))
    return NormInequality(key, left, right, formula)
