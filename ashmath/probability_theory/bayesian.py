"""Bayes: from what you thought and what you saw to what you should think now."""

from ..core.functions import exp, ln, sqrt
from ..core.num import Num
from . import laws as L
from .random_variables import _more_digits, _numeric, RandomVariable

__all__ = ["bayes", "posterior"]


def bayes(prior, *likelihoods):
    """Bayes's theorem: the chances of some explanations after you saw something.

    Parameters
    ----------
    prior : dict
        ``{explanation: chance}`` from before. The chances can have any total, such as {"a": 1, "b": 1}.
    *likelihoods : dict
        ``{explanation: chance}`` of what you saw, if that explanation is true. For several things that are
        independent when you know the explanation, give a dict for each.

    Returns
    -------
    dict
        The chance of each explanation now. They add up to 1.

    Raises
    ------
    ValueError
        If chances are below 0, an explanation is missing, or what you saw can't happen.

    See Also
    --------
    posterior : For an unknown number, with a distribution.
    probability : ``probability(A, given=B)`` for random variables.

    Notes
    -----
    P(A given B) = P(B given A) P(A) / P(B).

    Examples
    --------
    One person in 1000 has an illness. A test finds it in 99 % of the ill, but also in 2 % of the healthy. If the
    test says ill, you are still probably healthy:

    >>> now = bayes({"ill": "0.001", "healthy": "0.999"}, {"ill": "0.99", "healthy": "0.02"})
    >>> round(now["ill"], 4)
    Num('0.0472')

    After two such tests:

    >>> test = {"ill": "0.99", "healthy": "0.02"}
    >>> round(bayes({"ill": "0.001", "healthy": "0.999"}, test, test)["ill"], 4)
    Num('0.7104')
    """
    with _more_digits():
        weights = {name: Num(p) for name, p in prior.items()}
        for seen in likelihoods:
            missing = [name for name in weights if name not in seen]
            if missing:
                raise ValueError(f"there is no likelihood for {missing[0]!r}")
            weights = {name: w * Num(seen[name]) for name, w in weights.items()}
        if any(not w.is_real() or w < 0 for w in weights.values()):
            raise ValueError("chances must be 0 or more")
        total = sum(weights.values(), Num(0))
        if not total:
            raise ValueError("what you saw can't happen with any of these")
        weights = {name: w / total for name, w in weights.items()}
    return {name: w + 0 for name, w in weights.items()}


def _coin(x, p, sd):
    if x not in (0, 1):
        raise ValueError('for "coin", the data must be 0 and 1')
    return ln(p) if x == 1 else ln(1 - p)


def _whole(x, least):
    if not x.is_integer() or x < least:
        raise ValueError(f"for this model, the data must be whole numbers of {least} or more")


def _poisson(x, mean, sd):
    _whole(x, 0)
    return x * ln(mean) - mean


def _geometric(x, p, sd):
    _whole(x, 1)
    return ln(p) + (x - 1) * ln(1 - p) if x > 1 else ln(p)


def _exponential(x, rate, sd):
    if x < 0:
        raise ValueError('for "exponential", the data must be 0 or more')
    return ln(rate) - rate * x


def _normal(x, mean, sd):
    return -((x - mean) / sd) ** 2 / 2


# the logarithm of the chance of x up to a constant, and from where to where the unknown number can be
_MODELS = {"coin": (_coin, 0, 1), "poisson": (_poisson, 0, None), "geometric": (_geometric, 0, 1),
           "exponential": (_exponential, 0, None), "normal": (_normal, None, None)}


def posterior(prior, data, model, sd=None):
    """What you know about an unknown number after you saw data, by Bayes's theorem.

    Parameters
    ----------
    prior : RandomVariable
        What you knew before.
    data : list of number
        What you saw. The numbers must be independent when you know the unknown one.
    model : str or function
        What the unknown number is: "coin" (the chance of a 1, for data of 0 and 1), "poisson" (the mean of
        counts), "geometric" (the chance of a success, for numbers of tries), "exponential" (the rate, 1/mean)
        or "normal" (the mean, when you know sd). Or a function (x, unknown) with the chance or density of x.
    sd : number, optional
        For "normal", the standard deviation of the data.

    Returns
    -------
    RandomVariable
        The unknown number now. .mean() is the best guess, and .interval(0.95) has it with a chance of 95 %.

    Raises
    ------
    ValueError
        If the data doesn't fit the model, or can't happen for any number that the prior allows.

    See Also
    --------
    bayes : For a few explanations.
    maximum_likelihood : Without a prior.

    Notes
    -----
    The density goes with the prior density times the chance of the data. If the prior is a beta variable for "coin" and
    "geometric", a gamma one for "poisson" and "exponential", or a normal one for "normal", the answer is one of the same
    kind, with exact numbers. Else it is worked out with integrals, to about 12 digits.

    Examples
    --------
    A coin that you know nothing about shows 7 heads in 10 throws:

    >>> p = posterior(RandomVariable.uniform(), [1]*7 + [0]*3, "coin")
    >>> p
    <random variable: beta(8, 4)>
    >>> probability(p > 0.5)
    Num('0.88671875')
    >>> [round(x, 3) for x in p.interval(0.95)]
    [Num('0.39'), Num('0.891')]

    A length that was guessed as 100 +- 5, and then measured three times:

    >>> posterior(RandomVariable.normal(100, 5), [104, 107, 105], "normal", sd=2)
    <random variable: normal(105.063, 1.12509)>

    A prior of another kind:

    >>> p = posterior(RandomVariable.uniform(0.5, 1), [1]*7 + [0]*3, "coin")
    >>> p.mean()
    Num('0.696953010279')
    """
    if not isinstance(prior, RandomVariable):
        raise TypeError("the prior must be a RandomVariable")
    if isinstance(model, str) and model not in _MODELS:
        raise ValueError(f"the model must be a function or one of {', '.join(_MODELS)}")
    data = [Num(x) for x in data]
    if (model == "normal") != (sd is not None):
        raise ValueError('sd is needed for "normal", and only for that')
    sd = None if sd is None else L.D._positive(sd, "sd")
    law = prior._law()
    if isinstance(model, str):
        for x in data:                               # sees data that doesn't fit
            _MODELS[model][0](x, Num("0.5"), sd)
    if isinstance(model, str) and law is not None:
        with _more_digits():
            found = _same_kind(law, data, model, sd)
        if found is not None:
            return RandomVariable._of_law(found)
    if isinstance(model, str):
        chance, low, high = _MODELS[model]
    else:
        def chance(x, unknown, sd):
            p = Num(model(x, unknown))
            if p < 0:
                raise ValueError("the chance of data can't be below 0")
            return ln(p) if p else None
        low = high = None

    def log_chance(unknown):
        """The logarithm of the chance of all data, or None for 0."""
        if low is not None and unknown < low or high is not None and unknown > high:
            return None
        total = Num(0)
        for x in data:
            try:
                one = chance(x, unknown, sd)
            except (ValueError, ZeroDivisionError):       # the logarithm of 0
                if not isinstance(model, str):
                    raise
                one = None
            if one is None:
                return None
            total += one
        return total
    if prior.is_discrete():
        with _more_digits():
            table = prior._table_law().chances
            logs = {x: log_chance(x) for x in table}
            top = max((v for v in logs.values() if v is not None), default=None)
            if top is None:
                raise ValueError("this data can't happen for any number that the prior allows")
            weights = {x: p * exp(logs[x] - top) for x, p in table.items() if logs[x] is not None}
            total = sum(weights.values(), Num(0))
            return RandomVariable._of_law(L.Table({x: w / total for x, w in weights.items()}))
    return _numeric(lambda: _by_integrals(prior, log_chance, low, high))


def _same_kind(law, data, model, sd):
    """The posterior if it is of the same kind as the prior, else None."""
    n, total = len(data), sum(data, Num(0))
    if isinstance(law, L.Uniform) and (law.low, law.high) == (0, 1):
        law = L.Beta(1, 1)
    if model == "normal" and isinstance(law, L.Normal):
        weight = 1 / law.sd ** 2 + n / sd ** 2
        return L.Normal((law.mean / law.sd ** 2 + total / sd ** 2) / weight, 1 / sqrt(weight))
    if model == "coin" and isinstance(law, L.Beta):
        return L.Beta(law.a + total, law.b + n - total)
    if model == "geometric" and isinstance(law, L.Beta):
        return L.Beta(law.a + n, law.b + total - n)
    if model == "poisson" and isinstance(law, L.Gamma):
        return L.Gamma(law.shape + total, 1 / (1 / law.scale + n))
    if model == "exponential" and isinstance(law, L.Gamma):
        return L.Gamma(law.shape + n, 1 / (1 / law.scale + total))
    return None


def _by_integrals(prior, log_chance, low, high):
    law = prior._law()
    ends = [law.low, law.high] if law is not None else [None, None]
    if low is not None:
        ends[0] = max(ends[0], Num(low)) if ends[0] is not None else Num(low)
    if high is not None:
        ends[1] = min(ends[1], Num(high)) if ends[1] is not None else Num(high)
    density = law.pdf if law is not None else prior.pdf

    def height(x):
        p = density(x)
        v = log_chance(x) if p else None
        return None if v is None else v + ln(p)
    # look for the peak, first between the marks of the prior and then closer
    first = ends[0] if ends[0] is not None else prior.quantile("1e-9")
    last = ends[1] if ends[1] is not None else prior.quantile("1e-9", upper=True)
    a, b, best = first, last, None
    for _ in range(12):
        places = [a + (b - a) * k / 24 for k in range(1, 24)] + ([best] if best is not None else [])
        found = [(v, x) for v, x in ((height(x), x) for x in places) if v is not None]
        if not found:
            raise ValueError("this data can't happen for any number that the prior allows")
        top, best = max(found)
        a, b = max(first, best - (b - a) / 12), min(last, best + (b - a) / 12)
    # how far out it has gone down by a factor e and by e**30
    marks = [best]
    for sign, end in ((-1, first), (1, last)):
        for down in (1, 30):
            near, far = Num(0), abs(end - best)
            for _ in range(40):
                middle = (near + far) / 2
                v = height(best + sign * middle)
                near, far = (middle, far) if v is not None and v > top - down else (near, middle)
            marks.append(best + sign * far)

    def f(x):
        v = height(x)
        return Num(0) if v is None else exp(v - top)
    return RandomVariable._of_law(L.Density(f, ends[0], ends[1], sorted(set(marks)), text="posterior"))
