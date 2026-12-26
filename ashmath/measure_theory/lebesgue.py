"""Lebesgue's integral and what belongs to it: simple functions, level sets, rearrangements and maximal functions."""

from ..calculus.series import _infinite, inf
from ..core.functions import floor
from ..core.num import Num
from ..topology.real_sets import RealSet
from .integrating import _as_set, _ends, _is_unbounded, _largest, _looks, _real, _rounded, _where_positive
from .measures import Measure

__all__ = ["SimpleFunction", "simple_approximation", "lebesgue_integral", "level_set", "distribution_function",
           "decreasing_rearrangement", "essential_supremum", "maximal_function"]


class SimpleFunction:
    """A function with finitely many values, each on a set of real numbers.

    Parameters
    ----------
    *pieces : pairs
        (value, set). The set is a RealSet or a text like "[0, 1)". Where sets overlap, the values add up, and outside of
        all sets the function is 0.

    See Also
    --------
    simple_approximation : Makes one that is close to another function.
    piecewise : Pieces that can be any functions.

    Notes
    -----
    Sums, products and multiples of simple functions are simple functions too. Lebesgue's integral starts here: that of
    a simple function is the sum of each value times the measure of its set.

    Examples
    --------
    >>> f = SimpleFunction((2, "[0, 3]"), (5, "(1, 2)"))
    >>> f
    SimpleFunction((2, '[0, 1] | [2, 3]'), (7, '(1, 2)'))
    >>> f(1.5), f(1), f(10)
    (Num('7'), Num('2'), Num('0'))
    >>> f.integral()
    Num('11')
    >>> f.integral(dirac_measure(1.5))
    Num('7')
    """

    def __init__(self, *pieces):
        found = {}
        for value, S in pieces:
            value, S = Num(value), _as_set(S)
            new = {}
            for v, T in found.items():
                for w, U in ((v, T - S), (v + value, T & S)):
                    if U:
                        new[w] = new.get(w, RealSet()) | U
                S = S - T
            if S:
                new[value] = new.get(value, RealSet()) | S
            found = new
        self.pieces = sorted(((v, S) for v, S in found.items() if v), key=lambda p: (p[0].real, p[0].imag))

    def __call__(self, x):
        return next((v for v, S in self.pieces if x in S), Num(0))

    def __repr__(self):
        return f"SimpleFunction({', '.join(f'({v}, {str(S)!r})' for v, S in self.pieces)})"

    def __eq__(self, other):
        return self.pieces == other.pieces if isinstance(other, SimpleFunction) else NotImplemented

    __hash__ = None

    def __add__(self, other):
        return SimpleFunction(*self.pieces, *other.pieces) if isinstance(other, SimpleFunction) else NotImplemented

    def __mul__(self, other):
        if isinstance(other, SimpleFunction):
            return SimpleFunction(*[(v * w, S & T) for v, S in self.pieces for w, T in other.pieces])
        try:
            k = Num(other)
        except (TypeError, ValueError):
            return NotImplemented
        return SimpleFunction(*[(v * k, S) for v, S in self.pieces])

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other if isinstance(other, SimpleFunction) else NotImplemented

    def integral(self, measure=None):
        """The sum of each value times the measure of its set. Without a measure it's Lebesgue's, the length."""
        total = Num(0)
        for v, S in self.pieces:
            size = S.length() if measure is None else measure(S)
            if _is_unbounded(size):
                return inf if v.is_real() and v > 0 else -inf
            total += v * size
        return total


def level_set(f, above, on=None, breaks=()):
    """The set where a function is above a number.

    Parameters
    ----------
    f : function
        A real function of one variable.
    above : number
        The number.
    on : RealSet, str or pair, optional
        Where to look. All real numbers if you leave it out.
    breaks : list, optional
        Places where f jumps.

    Returns
    -------
    RealSet
        All x with f(x) > above. The ends of its intervals are left out.

    See Also
    --------
    distribution_function : How long this set is.
    proven_roots : All roots of a function, with proof.

    Notes
    -----
    It looks at 400 places of each interval of on, so it can miss parts that are much smaller than that.

    Examples
    --------
    >>> level_set(lambda x: x**2, 4, "[-5, 3]")
    RealSet('(-5, -2)', '(2, 3)')
    """
    above = _real(above, "this")
    old = Num.precision
    Num.precision = old + 10
    try:
        S = _where_positive(lambda x: Num(f(x)).real - above, _as_set(on), breaks)
    finally:
        Num.precision = old
    out = RealSet()
    for a, b in _ends(S):
        out = out | RealSet.interval(*(x if _infinite(x) else _rounded(x, 20, 1) for x in (a, b)))
    return out


def distribution_function(f, t, on=None, measure=None, breaks=()):
    """The measure of the set where a function is larger than t in size.

    Parameters
    ----------
    f : function
        A function of one variable.
    t : number
        The number, 0 or more.
    on : RealSet, str or pair, optional
        Where to look. All real numbers if you leave it out.
    measure : Measure, optional
        The measure. The length if you leave it out.
    breaks : list, optional
        Places where f jumps.

    Returns
    -------
    Num or inf
        The measure of all x with ``|f(x)| > t``.

    See Also
    --------
    level_set : The set itself.
    decreasing_rearrangement : The inverse of this function.
    LorentzSpace : Norms made from it.

    Notes
    -----
    The integral of ``|f|`` is the integral of this function over all t from 0 to inf (the layer cake formula).

    Examples
    --------
    >>> distribution_function(lambda x: 1/x, 2, "(0, 1]")
    Num('0.5')
    >>> distribution_function(sin, 0.5, (0, pi()))
    Num('2.09439510239319549232')
    """
    t = _real(t, "t")
    if t < 0:
        raise ValueError("t must be 0 or more")
    S = level_set(lambda x: abs(Num(f(x))), t, on, breaks)
    return S.length() if measure is None else measure(S)


def decreasing_rearrangement(f, s, on=None, measure=None, breaks=()):
    """The decreasing rearrangement of a function: its values put in order, the largest first.

    Parameters
    ----------
    f : function
        A function of one variable.
    s : number
        Where to get the new function, above 0.
    on : RealSet, str or pair, optional
        Where f lives. All real numbers if you leave it out.
    measure : Measure, optional
        The measure. The length if you leave it out.
    breaks : list, optional
        Places where f jumps.

    Returns
    -------
    Num
        The smallest t for which ``|f|`` is above t only on a set of measure s or less. It has about 12 digits.

    See Also
    --------
    distribution_function : The measure of the set where f is above t.
    LorentzSpace : Norms made from it.

    Examples
    --------
    >>> decreasing_rearrangement(lambda x: 1 - abs(x - 1), 0.5, "[0, 2]", breaks=[1])
    Num('0.75')
    """
    s = _real(s, "s")
    if s <= 0:
        raise ValueError("s must be above 0")

    def fits(t):
        size = distribution_function(f, t, on, measure, breaks)
        return not _is_unbounded(size) and size <= s
    if fits(0):
        return Num(0)
    low, high = Num(0), Num(1)
    while not fits(high):
        low, high = high, high * 2
        if high > Num(10) ** 300:
            raise ArithmeticError("this function is larger than any number on a set of this size")
    for _ in range(48):
        middle = (low + high) / 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    return _rounded(high, 12)


def essential_supremum(f, on=None, breaks=()):
    """The essential supremum of a function: its largest value, without what happens only on a set of length 0.

    Parameters
    ----------
    f : function
        A real function of one variable.
    on : RealSet, str or pair, optional
        Where to look. All real numbers if you leave it out.
    breaks : list, optional
        Places where f jumps, has a corner or blows up.

    Returns
    -------
    Num or inf
        The value.

    See Also
    --------
    maximize : The top near a place.
    proven_maximum : With proof.
    LebesgueSpace : With p = inf it uses this for the size of f.

    Notes
    -----
    It looks at 200 places of each interval and then for the top next to the largest one, so it can miss peaks that are
    much thinner than that.

    Examples
    --------
    >>> essential_supremum(lambda x: x*exp(-x), "[0, inf)") == exp(-1)
    True
    >>> essential_supremum(lambda x: 1/x, "(0, 1]")
    inf
    >>> essential_supremum(lambda x: 100 if x == 0.5 else x, "[0, 1]")
    Num('1')
    """
    return _largest(lambda x: Num(f(x)).real, _as_set(on), breaks)


def lebesgue_integral(f, on=None, measure=None, breaks=()):
    """Lebesgue's integral of a function, over any set and with any measure.

    Parameters
    ----------
    f : function or SimpleFunction
        A function of one variable.
    on : RealSet, str or pair, optional
        The set. All real numbers if you leave it out.
    measure : Measure, optional
        The measure. The length if you leave it out.
    breaks : list, optional
        Places where f jumps, has a corner or blows up.

    Returns
    -------
    Num or inf
        The integral. It's inf or -inf if only the part above 0 or the part below 0 is infinite.

    Raises
    ------
    ArithmeticError
        If both parts are infinite. Then there is no Lebesgue integral, even if integral() has a limit for it.

    See Also
    --------
    integral : The ordinary one, faster and with more digits.
    level_set : The sets that Lebesgue cuts the line into.

    Examples
    --------
    >>> lebesgue_integral(lambda x: 1/sqrt(x), "(0, 1]")
    Num('2')
    >>> lebesgue_integral(lambda x: 1/x, "(0, 1]")
    inf
    >>> lebesgue_integral(lambda x: x, "[0, 1] | [2, 3]")
    Num('3')
    >>> lebesgue_integral(lambda x: x**2, measure=cantor_measure())
    Num('0.375')
    """
    measure = Measure(1) if measure is None else measure
    if isinstance(f, SimpleFunction):
        return (f * SimpleFunction((1, _as_set(on)))).integral(measure)
    S = _as_set(on)
    try:
        signs = {Num(f(x)).real > 0 for D in [d[1] for d in measure._densities] for a, b in _ends(S & D)
                 for x in _looks(a, b, 100) if Num(f(x)).real}
    except (ArithmeticError, ValueError):
        signs = {True, False}
    if len(signs) < 2 and measure._is_plus():
        if signs == {False}:
            value = measure.integral(lambda x: -f(x), S, breaks)
            return -inf if _is_unbounded(value) else -value
        return measure.integral(f, S, breaks)
    corners = _with_corners(f, S, measure, breaks)
    if not _is_unbounded(measure.variation().integral(lambda x: abs(Num(f(x))), S, corners)):
        return measure.integral(f, S, breaks)
    plus, minus = (measure.integral(lambda x, s=s: _part(f(x), s), S, corners) for s in (1, -1))
    if _is_unbounded(plus) and _is_unbounded(minus):
        raise ArithmeticError("the parts of this function above and below 0 both have an infinite integral")
    return inf if _is_unbounded(plus) else -inf if _is_unbounded(minus) else _rounded(plus - minus)


def _part(v, sign):
    v = Num(v).real * sign
    return v if v > 0 else Num(0)


def _with_corners(f, S, measure, breaks):
    """breaks, and the places where f goes through 0."""
    found = [_real(b) for b in breaks]
    for _, D, _ in measure._densities:
        P = _where_positive(lambda x: Num(f(x)).real, S & D, breaks)
        found += [x for pair in _ends(P) for x in pair if not _infinite(x)]
    return sorted(set(found))


def simple_approximation(f, n, on=None, breaks=()):
    """The usual simple function below a function that is never below 0.

    Its values are the multiples of ``1/2**n`` up to n. For larger n it goes up to f everywhere, and by monotone
    convergence its integral goes up to that of f.

    Parameters
    ----------
    f : function
        A real function, 0 or more.
    n : int
        How fine it is.
    on : RealSet, str or pair, optional
        Where f lives. All real numbers if you leave it out.
    breaks : list, optional
        Places where f jumps.

    Returns
    -------
    SimpleFunction
        The function that is f, rounded down to a multiple of ``1/2**n``, but at most n.

    See Also
    --------
    level_set : Its sets.

    Examples
    --------
    >>> simple_approximation(lambda x: x, 1, "[0, 1]")
    SimpleFunction((0.5, '(0.5, 1)'))
    >>> [simple_approximation(lambda x: x, n, "[0, 1]").integral() for n in (1, 2, 5)]
    [Num('0.25'), Num('0.375'), Num('0.484375')]
    """
    if not isinstance(n, int) or not 0 < n < 12:
        raise ValueError("n must be a whole number from 1 to 11")
    top, S = _largest(lambda x: Num(f(x)).real, _as_set(on), breaks), _as_set(on)
    most = n * 2 ** n if _is_unbounded(top) else min(n * 2 ** n, int(floor(top * 2 ** n)))
    step = Num(1) / 2 ** n
    return SimpleFunction(*[(step, level_set(f, k * step, S, breaks)) for k in range(1, most + 1)])


def maximal_function(f, x, on=None, breaks=()):
    """The Hardy-Littlewood maximal function: the largest mean of ``|f|`` over an interval around x.

    Parameters
    ----------
    f : function
        A function of one variable.
    x : number
        The middle of the intervals.
    on : RealSet, str or pair, optional
        Where f lives. It counts as 0 outside. All real numbers if you leave it out.
    breaks : list, optional
        Places where f jumps, has a corner or blows up.

    Returns
    -------
    Num
        The supremum over all r > 0 of the mean of ``|f|`` from x - r to x + r. It has about 10 digits.

    See Also
    --------
    distribution_function : By the maximal inequality, this function is above t on a set of size 3/t times the
        integral of ``|f|`` at most.

    Examples
    --------
    >>> maximal_function(lambda t: 1, 2, "[0, 1]")
    Num('0.25')
    """
    x, S = _real(x, "x"), _as_set(on)
    ends = [e for pair in _ends(S) for e in pair if not _infinite(e)] + [_real(b) for b in breaks]
    mu = Measure(lambda t: abs(Num(f(t))), S, breaks=breaks)

    def mean(r):
        return Num(mu(RealSet.interval(x - r, x + r))) / (2 * r)
    radii = sorted({Num(2) ** (Num(k) / 4) for k in range(-40, 41)} | {abs(e - x) for e in ends if e != x})
    values = [mean(r) for r in radii]
    k = values.index(max(values))
    best, low, high = values[k], radii[max(k - 1, 0)], radii[min(k + 1, len(radii) - 1)]
    for _ in range(40):
        a, b = low + (high - low) / 3, high - (high - low) / 3
        u, v = mean(a), mean(b)
        best = max(best, u, v)
        low, high = (a, high) if u < v else (low, b)
    if x in S and k == 0:                                 # the largest mean is that of tiny intervals
        best = max(best, abs(Num(f(x))))
    return _rounded(best, 10)
