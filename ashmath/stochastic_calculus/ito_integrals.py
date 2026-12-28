"""Integrals with Brownian motion, as formulas."""

from ..core.expressions import _K, _put, _simplify, _text, _var_names, Expr
from ..core.functions import sqrt
from ..core.num import Num
from ..probability_theory.formulas import _ids
from ..stochastic_processes.chances import _count_of, _Digits, _done, _positive_number
from .ito_formulas import _add_up, _antiderivative, _is_zero, _named, _parts, _polynomial, _slope, _traced

__all__ = ["ito_integral", "ItoIntegral", "iterated_ito_integral", "quadratic_variation"]


class ItoIntegral:
    """The integral of f(s, W(s)) dW(s) from 0 to t, as ito_integral finds it.

    Parameters
    ----------
    f : function
        What is integrated, a formula in the time and W.
    formula : function
        The part of the integral that depends only on t and W(t).
    rest : function or None
        If this isn't None, the integral of rest(s, W(s)) ds from 0 to t has to be taken away from the formula. It needs the whole path.

    See Also
    --------
    ito_integral : Makes it.

    Examples
    --------
    >>> J = ito_integral(lambda W: W**2)
    >>> J.formula, J.rest
    (lambda t, W: W**3/3, lambda t, W: W)
    >>> J.variance(2)
    Num('8')
    """

    def __init__(self, f, formula, rest):
        self.f, self.formula, self.rest = f, formula, rest

    def mean(self):
        """The average, which is always 0."""
        return Num(0)

    def variance(self, time):
        """The variance at this time: the integral of the average of f(s, W(s))**2, by Itô's isometry."""
        return self.covariance(self, time)

    def covariance(self, other, time):
        """The covariance with another ItoIntegral of the same Brownian motion."""
        time = _positive_number(time, "the time", zero=True)
        if not time:
            return Num(0)
        tree = _simplify(self.f.tree * other.f.tree)
        poly = _polynomial(tree, [0, 1])
        if poly is not None:                             # the average of W**(2k) is 1*3*5*...*(2k - 1) * s**k
            with _Digits():
                out = Num(0)
                for (i, j), c in poly.items():
                    if j % 2 == 0:
                        odd = Num(1)
                        for k in range(1, j, 2):
                            odd *= k
                        power = i + j // 2 + 1
                        out += c * odd * time ** power / power
            return _done(out)
        from ..calculus.integrals import integral
        from ..calculus.quadrature import gauss_rule
        product = _named(tree, ["t", "W"])
        old = Num.precision
        try:
            Num.precision = 25
            if 1 in _ids(tree):
                rule = [(Num(x), Num(w)) for x, w in zip(*gauss_rule("hermite", 60))]
                total = sum((w for _, w in rule), Num(0))

                def average(s):
                    size = sqrt(2 * s)
                    return sum((w * product(s, size * x) for x, w in rule), Num(0)) / total
            else:
                def average(s):
                    return product(s, Num(0))
            # With s = u**2 there is no root of s in it
            out = integral(0, sqrt(time), lambda u: 2 * u * average(u * u), precision=12)
        finally:
            Num.precision = old
        return Num(f"{Num(out):.12}")

    def along(self, path):
        """The sum of f(t, W) times the next step of W along a path, a list of (t, W) from BrownianMotion().simulate. It is close to the integral if the steps are
        small."""
        out = 0.0
        for (t, w), (_, v) in zip(path, path[1:]):
            out += float(self.f(Num(t), Num(w))) * (v - w)
        return out

    def __repr__(self):
        text = self.formula.text
        if self.rest is not None:
            text += f" - integral of {_bracketed(self.rest)} dt"
        return f"<integral of {_bracketed(self.f)} dW = {text}>"


def _bracketed(f):
    text, level = _text(f.tree, f.vars)
    return text if level > 1 else f"({text})"


def ito_integral(f):
    """Integrate a function of the time and of Brownian motion W with dW, from 0 to t.

    Parameters
    ----------
    f : function
        A function of W, or of the time and W.

    Returns
    -------
    ItoIntegral
        .formula has the part that depends on t and W(t) only, and .rest what must be integrated along the path, or None.

    Raises
    ------
    ValueError
        If no formula is found for the antiderivative in W.

    See Also
    --------
    ItoProcess.ito : The opposite: how a function changes.
    integral : Integrals with dx.

    Notes
    -----
    With the antiderivative F of f in W, Itô's formula says that the integral is F(t, W) - F(0, 0) minus the integral of F_t + F_WW/2 along the path. In an ordinary
    integral that last part would not be there.

    The integral is a martingale: its average is 0.

    Examples
    --------
    >>> ito_integral(lambda W: W)
    <integral of W dW = (W**2 - t)/2>
    >>> ito_integral(lambda t, W: exp(W - t/2))
    <integral of exp(W - t/2) dW = exp(-t/2)*exp(W) - 1>
    >>> ito_integral(lambda t, W: t)
    <integral of t dW = t*W - integral of W dt>
    """
    names = _var_names(f)
    if len(names) not in (1, 2):
        raise ValueError("f must be a function of W, or of the time and W")
    tree = _traced(f, len(names), "f")
    if isinstance(tree, list):
        raise ValueError("f must give one number")
    if len(names) == 1:
        tree, names = _put(tree, [Expr("x", 1)], {}), ["t" if names[0] != "t" else "s", names[0] if names[0] != "x" else "W"]
    tree = _simplify(tree)
    try:
        F = _add_up(g * _antiderivative(h, 1) for g, h in _parts(tree, 1, {0}))
    except ValueError as problem:
        raise ValueError(f"no formula was found for the antiderivative: {problem}") from None
    F = _simplify(F)
    rest = _simplify(_slope(F, 0) + _slope(_slope(F, 1), 1) / 2)
    begin = _put(F, [_K(0), _K(0)], {})
    if _is_zero(rest, 2, F):
        rest, slow = None, _K(0)
    else:
        try:                                             # what depends only on the time can be integrated
            parts = [(g, h) for g, h in _parts(rest, 1, {0})]
            free = [_simplify(g * h) for g, h in parts]
            slow = _antiderivative(_add_up(p for p in free if 1 not in _ids(p)), 0)
            slow = slow - _put(slow, [_K(0)], {})
            rest = _simplify(_add_up(p for p in free if 1 in _ids(p)))
            rest = None if rest.op == "c" and not rest.args[0] else rest
        except ValueError:
            slow = _K(0)
    formula = _simplify(F - begin - slow) if rest is not None or slow.op != "c" else _simplify(F - begin)
    return ItoIntegral(_named(tree, names), _named(formula, names), None if rest is None else _named(rest, names))


def iterated_ito_integral(n):
    """The integral of dW dW ... dW, n times over all times in order from 0 to t, as a formula.

    Parameters
    ----------
    n : int
        How many times.

    Returns
    -------
    function
        A formula in t and W(t).

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    ito_integral : Any function once.
    hermite : The polynomials behind it.

    Notes
    -----
    It is t**(n/2)/n! times the Hermite polynomial He_n of W/sqrt(t). Each of them is the integral of the one before. Those for different n have the covariance 0, and
    all functions of W(t) are sums of them. The variance is t**n/n!.

    Examples
    --------
    >>> iterated_ito_integral(2)
    lambda t, W: (W**2 - t)/2
    >>> iterated_ito_integral(3)
    lambda t, W: W**3/6 - t*W/2
    """
    n = _count_of(n, "n")
    t, W = Expr("x", 0), Expr("x", 1)
    bottom = [1]
    for k in range(1, n + 1):
        bottom.append(bottom[-1] * k)
    parts = []
    for k in range(n // 2 + 1):                          # (-t/2)**k/k! * W**(n - 2k)/(n - 2k)!
        c = bottom[k] * bottom[n - 2 * k] * 2 ** k
        part = (t ** k if k else _K(1)) * (W ** (n - 2 * k) if n > 2 * k else _K(1)) / c
        parts.append(-part if k % 2 else part)
    return _named(_simplify(_add_up(parts)), ["t", "W"])


def quadratic_variation(path):
    """Add up the squares of the steps of a path.

    Parameters
    ----------
    path : list
        Numbers, or pairs (time, value) such as those from ItoProcess.simulate.

    Returns
    -------
    list of float
        The sum up to each place, 0 at the first one.

    See Also
    --------
    BrownianMotion.simulate, ItoProcess.simulate : Random paths.

    Notes
    -----
    For a smooth function it goes to 0 with smaller steps. For Brownian motion it goes to the time, or to sd**2 times the time. That is why Itô's formula has a second
    derivative, and the rule dW**2 = dt.

    Examples
    --------
    >>> path = BrownianMotion(sd=2).simulate(3, 20000, seed=1)
    >>> round(quadratic_variation(path)[-1], 1)
    12.0
    """
    values = [float(v[1]) if isinstance(v, (tuple, list)) else float(v) for v in path]
    out = [0.0] if values else []
    for a, b in zip(values, values[1:]):
        out.append(out[-1] + (b - a) ** 2)
    return out
