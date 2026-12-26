"""How far apart two measures are, and how maps change them."""

from ..calculus.series import _infinite, inf, nsum
from ..calculus.derivatives import derivative
from ..core.expressions import _CantWrite, Expr
from ..core.functions import ln, sqrt
from ..core.num import Num
from ..topology.real_sets import RealSet
from .finite_measures import FiniteMeasure
from .integrating import _as_set, _ends, _integrate, _more_digits, _of_numbers, _real, _rounded, _where_positive
from .measures import _call, Measure

__all__ = ["measure_distance", "relative_entropy", "transfer_operator", "birkhoff_average"]


def _pairs(mu, nu):
    """[(weight in mu, weight in nu)] of all points, for two finite measures."""
    if mu.algebra != nu.algebra:
        raise ValueError("both measures need the same sigma-algebra")
    return [(mu._sum(a), nu._sum(a)) for a in mu.algebra.atoms()]


def _checked(mu, nu):
    if not (isinstance(mu, FiniteMeasure) and isinstance(nu, FiniteMeasure)
            or isinstance(mu, Measure) and isinstance(nu, Measure)):
        raise TypeError("this needs two Measures, or two FiniteMeasures")


def _compared(mu, nu, term):
    """The sum of term(p, q) over the weights of all points, plus the integral of term over the densities."""
    if isinstance(mu, FiniteMeasure):
        return sum((term(p, q) for p, q in _pairs(mu, nu)), Num(0))
    if mu._cantor or nu._cantor:
        raise ValueError("this only works for densities and points")
    if mu._series or nu._series:
        ends = [(a, b) for m in (mu, nu) for _, a, b in m._series]
        if any(_infinite(a) for a, _ in ends) or mu._atoms or nu._atoms or mu._densities or nu._densities:
            raise ValueError("weights at whole numbers only go together with each other, and must start somewhere")
        return nsum(lambda n: term(mu._weight_at(Num(n)), nu._weight_at(Num(n))), min(a for a, _ in ends), inf)
    total = sum((term(mu._atoms.get(x, Num(0)), nu._atoms.get(x, Num(0))) for x in {**mu._atoms, **nu._atoms}), Num(0))
    if not (mu._densities or nu._densities):
        return total
    f, S, b = mu._one_density()
    g, D, c = nu._one_density()
    cuts = {x for T in (S, D) for pair in _ends(T) for x in pair if not _infinite(x)} | set(b) | set(c)
    P = _where_positive(lambda x: mu.density(x) - nu.density(x), S | D, sorted(cuts))
    cuts |= {x for pair in _ends(P) for x in pair if not _infinite(x)}
    part = _integrate(lambda x: term(_call(f, x) if x in S else Num(0), _call(g, x) if x in D else Num(0)), S | D,
                      sorted(cuts), 15)
    return total + part


@_more_digits
def measure_distance(mu, nu, kind="total variation", p=1):
    """The distance between two measures.

    Parameters
    ----------
    mu, nu : Measure or FiniteMeasure
        The two measures, both of the same kind. For all but the first distance they should be probabilities.
    kind : str, optional
        * "total variation": the largest difference in the measure of a set, for probabilities. In general it's half of the
          integral of the difference in size.
        * "hellinger": from the square roots of the densities, between 0 and 1.
        * "kolmogorov": the largest difference between the two cdfs.
        * "wasserstein": how much it takes to move one to the other, which is weight times way. With p it's the p-th root of
          weight times way to the p.
    p : number, optional
        The power for "wasserstein", 1 or more.

    Returns
    -------
    Num
        The distance. For measures with densities, "wasserstein" has 10 digits for p = 1 and only 3 for other p.

    Raises
    ------
    ValueError
        If there is no such kind, or it doesn't work for these measures.

    See Also
    --------
    relative_entropy : Not a distance, but often used like one.
    hausdorff_distance : Between sets.

    Notes
    -----
    A FiniteMeasure has no order, so its points must be numbers for "kolmogorov" and "wasserstein".

    Examples
    --------
    >>> fair, loaded = FiniteMeasure.uniform(6), FiniteMeasure([0.1, 0.1, 0.1, 0.1, 0.1, 0.5])
    >>> measure_distance(fair, loaded)
    Num('0.33333333333333333333333333333333333333333333333333')
    >>> measure_distance(fair, loaded, "wasserstein")
    Num('1')
    >>> measure_distance(lebesgue_measure("[0, 1]"), lebesgue_measure("[0, 2]")*0.5, "wasserstein")
    Num('0.5')
    >>> measure_distance(dirac_measure(0), dirac_measure(0.1)), measure_distance(dirac_measure(0), dirac_measure(0.1), "wasserstein")
    (Num('1'), Num('0.1'))
    """
    _checked(mu, nu)
    old = Num.precision
    digits = old if isinstance(mu, FiniteMeasure) or not (mu._densities or nu._densities) else 14
    if kind == "total variation":
        return _rounded(_compared(mu, nu, lambda a, b: abs(a - b)) / 2, digits)
    if kind == "hellinger":
        return _rounded(sqrt(_compared(mu, nu, lambda a, b: abs(sqrt(a) - sqrt(b)) ** 2) / 2), digits)
    if kind not in ("kolmogorov", "wasserstein"):
        raise ValueError('the kind must be "total variation", "hellinger", "kolmogorov" or "wasserstein"')
    if isinstance(mu, FiniteMeasure):
        mu, nu = (Measure(atoms={x: w for x, w in m._weights.items()}) for m in (mu, nu))
    if mu._series or nu._series:
        raise ValueError("this doesn't work with weights at endlessly many whole numbers")
    places = sorted({x for m in (mu, nu) for x in m._atoms} | {
        x for m in (mu, nu) for _, S, b in m._densities for pair in _ends(S) for x in (*pair, *b) if not _infinite(x)})
    smooth = bool(mu._densities or nu._densities or mu._cantor or nu._cantor)

    def gap(x):
        return mu._cdf(x) - nu._cdf(x)
    if smooth:
        S = _all_but_tails(mu) | _all_but_tails(nu)
    if kind == "kolmogorov":
        from .integrating import _largest
        most = max((abs(gap(x)) for x in places), default=Num(0))
        return _rounded(max(most, _largest(lambda x: abs(gap(x)), S, places)) if smooth else most, digits)
    p = _real(p, "p")
    if p < 1:
        raise ValueError("p must be 1 or more")
    if not smooth:
        return _rounded(_moved(mu._atoms, nu._atoms, p) ** (1 / p), digits)
    if p == 1:
        total = Num(0)
        for sign in (1, -1):                              # smaller gaps than this are only rounding errors
            P = _where_positive(lambda x: sign * gap(x) - Num("1e-14"), S, places)
            total += sign * _integrate(_of_numbers(gap), P, places, 11)
        return _rounded(total, 10)
    low, high = S.lower, S.upper                          # 400 pieces, each with its weight in the middle
    cuts = [low + (high - low) * k / 400 for k in range(401)]
    first, second = ({(a + b) / 2: m._cdf(b) - m._cdf(a) for a, b in zip(cuts, cuts[1:])} for m in (mu, nu))
    return _rounded(_moved(first, second, p) ** (1 / p), 3)


def _all_but_tails(mu):
    """An interval with all of a probability measure but about 1e-13."""
    total, r = mu.total(), Num(1)
    while abs(mu._cdf(r) - total) > Num("1e-13") or abs(mu._cdf(-r)) > Num("1e-13"):
        r *= 2
        if r > 10 ** 6:
            raise ArithmeticError("one of these measures has too much far out")
    return RealSet.interval(-r, r)


def _moved(first, second, p):
    """The cost to move weights on a line to other places. The best way keeps the order."""
    first, second = ([[x, w] for x, w in sorted(m.items(), key=lambda q: q[0]) if w] for m in (first, second))
    total, i, j = Num(0), 0, 0
    while i < len(first) and j < len(second):
        w = min(first[i][1], second[j][1])
        total += w * abs(first[i][0] - second[j][0]) ** p
        first[i][1] -= w
        second[j][1] -= w
        i, j = i + (first[i][1] <= Num(10) ** (5 - Num.precision)), j + (second[j][1] <= Num(10) ** (5 - Num.precision))
    return total


@_more_digits
def relative_entropy(mu, nu):
    """The relative entropy of two probability measures, also called the Kullback-Leibler divergence.

    Parameters
    ----------
    mu, nu : Measure or FiniteMeasure
        The two measures, both of the same kind.

    Returns
    -------
    Num or inf
        The integral of ln(h) in mu, where h is the density of mu to nu. It's 0 if they are the same, and inf if mu has
        no density to nu.

    See Also
    --------
    Measure.radon_nikodym : The density.
    measure_distance : Real distances. By Pinsker's inequality, twice the square of the total variation is at most this.

    Examples
    --------
    >>> relative_entropy(FiniteMeasure([0.5, 0.5]), FiniteMeasure([0.25, 0.75]))
    Num('0.14384103622589046371960950299691371575175485544888')
    >>> relative_entropy(gaussian_measure(1), gaussian_measure())
    Num('0.5')
    >>> relative_entropy(dirac_measure(), gaussian_measure())
    inf
    """
    _checked(mu, nu)
    if isinstance(mu, FiniteMeasure):
        if not mu.is_absolutely_continuous(nu):
            return inf
    elif not (mu._series or nu._series) and not mu.is_absolutely_continuous(nu):
        return inf

    def term(a, b):
        return a * ln(a / b) if a and b else Num(0)
    value = _compared(mu, nu, term)
    return value if isinstance(mu, FiniteMeasure) else _rounded(value, 15)


def transfer_operator(branches):
    """The transfer operator of a map: what the map does to densities.

    Parameters
    ----------
    branches : list or function
        The inverse branches: the functions that give each point y the points x that the map sends to y. For endlessly many
        of them, a function ``branches(n)`` that gives the one for n = 1, 2, 3 and so on.

    Returns
    -------
    function
        It takes a density h, and gives the density after one step of the map as a function.

    See Also
    --------
    birkhoff_average : The mean over a path. For most paths it's the mean over the density that stays the same.
    Measure.pushforward : For maps with only one branch.
    FiniteMeasure.is_invariant : On finitely many points.

    Examples
    --------
    The map x -> 4x(1 - x) of [0, 1]. This density stays the same:

    >>> L = transfer_operator([lambda y: (1 - sqrt(1 - y))/2, lambda y: (1 + sqrt(1 - y))/2])
    >>> h = lambda x: 1/(pi()*sqrt(x*(1 - x)))
    >>> abs(L(h)(0.3) - h(Num("0.3"))) < Num("1e-45")
    True

    The map x -> 1/x - floor(1/x), which takes the first number off a continued fraction. Gauss found its density:

    >>> L = transfer_operator(lambda n: lambda y: 1/(n + y))
    >>> abs(L(lambda x: 1/(1 + x))(0.5) - 1/Num(1.5)) < Num("1e-45")
    True
    """
    if not callable(branches):
        branches = list(branches)
        if not branches:
            raise ValueError("this needs a branch")
        slopes = [derivative(b) for b in branches]

    def L(h):
        def density(y):
            y = Num(y)
            if callable(branches):
                def term(n):
                    if isinstance(n, Expr):
                        raise _CantWrite("a sum over branches is only worked out with numbers")
                    b = branches(n)
                    return abs(derivative(b)(y)) * h(b(y))
                return nsum(term, 1, inf)
            return sum((abs(s(y)) * h(b(y)) for b, s in zip(branches, slopes)), Num(0))
        return density
    return L


def birkhoff_average(step, f, start, n):
    """The mean of f over a path that a map makes: (f(x) + f(T(x)) + f(T(T(x))) + ...)/n.

    Parameters
    ----------
    step : function
        The map T.
    f : function
        What to take the mean of.
    start : anything
        The first point x.
    n : int
        How many points.

    Returns
    -------
    Num
        The mean. By Birkhoff's ergodic theorem it goes to the integral of f for almost every start, if T is ergodic.

    See Also
    --------
    FiniteMeasure.is_ergodic : Checks this for finitely many points.
    transfer_operator : Finds the measure.

    Notes
    -----
    A map like ``2*x % 1`` loses a digit every few steps, and with Num's decimal digits it isn't random after that. Raise
    Num.precision for long paths.

    Examples
    --------
    Steps around a circle whose size isn't a fraction are spread evenly, so 3/10 of them are below 0.3:

    >>> turn = lambda x: (x + sqrt(2)) % 1
    >>> birkhoff_average(turn, lambda x: x < 0.3, 0, 1000)
    Num('0.3')
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a whole number, 1 or more")
    total, x = Num(0), start
    for _ in range(n):
        value = f(x)
        total += int(value) if isinstance(value, bool) else value
        x = step(x)
    return total / n
