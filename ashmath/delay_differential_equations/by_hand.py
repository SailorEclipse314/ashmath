"""The method of steps: the first pieces of a solution as formulas."""

from ..core.expressions import _arity, _call, _evaluate, _Formula, _K, _put, _simplify, Expr
from ..core.fraction import Fraction
from ..core.num import Num
from ..core.vector import _is_function
from ..probability_theory.formulas import _ids
from ..stochastic_calculus.ito_formulas import _antiderivative, _polynomial, _slope, _traced
from ..stochastic_processes.chances import _as_number

__all__ = ["delay_formulas"]


def _products(tree):
    """The formula as a list of (exact number, power of t, {key: (another factor, its power)}, (r, c) for exp(r*t + c)), one for each product in the sum."""
    op, args = tree.op, tree.args
    one = Fraction(1), 0, {}, (Num(0), Num(0))

    def times(a, b):
        out = []
        for c, k, f, (r, s) in a:
            for d, m, g, (u, v) in b:
                both = dict(f)
                for key, (factor, power) in g.items():
                    both[key] = factor, power + (both[key][1] if key in both else 0)
                out.append((c * d, k + m, both, (r + u, s + v)))
        return out
    if op == "x":
        return [(Fraction(1), 1, {}, one[3])]
    if op == "c" and args[0].is_real():
        v = _as_number(args[0])
        if isinstance(v, Fraction):
            return [(v, 0, {}, one[3])]
    if op == "neg":
        return times([(Fraction(-1), 0, {}, one[3])], _products(args[0]))
    if op in ("+", "-"):
        return _products(args[0]) + (_products(args[1]) if op == "+" else _products(-args[1]))
    if op == "*":
        return times(_products(args[0]), _products(args[1]))
    if op == "/":
        below = _products(args[1])
        if len(below) == 1 and not below[0][1] and not below[0][2] and below[0][0]:
            c, _, _, (r, s) = below[0]
            return times(_products(args[0]), [(1 / c, 0, {}, (-r, -s))])
    if op == "**" and args[1].op == "c" and args[1].args[0].is_integer() and 0 < args[1].args[0] <= 20:
        out = base = _products(args[0])
        for _ in range(int(args[1].args[0]) - 1):
            out = times(out, base)
        return out
    if op == "f" and args[0] == "exp":
        power = _polynomial(args[1], [0]) if _ids(args[1]) <= {0} else None
        if power is not None and set(power) <= {(0,), (1,)}:
            return [(Fraction(1), 0, {}, (power.get((1,), Num(0)), power.get((0,), Num(0))))]
    return [(Fraction(1), 0, {tree.key: (tree, 1)}, one[3])]


def _joined(tree):
    """The same formula with one exp in each product, and with equal products added up."""
    found = {}
    for c, k, factors, (r, s) in _products(tree):
        key = str(r), -k, str(s), tuple(sorted((str(key), power) for key, (_, power) in factors.items()))
        before = found[key][0] if key in found else 0
        found[key] = before + c, k, factors, (r, s)
    out = _K(0)
    for _, (c, k, factors, (r, s)) in sorted(found.items(), key=lambda item: item[0][:2]):
        if not c:
            continue
        part = _K(1)
        for factor in [Expr("x", 0) ** k] * (k > 0) + [f ** p if p > 1 else f for f, p in factors.values()]:
            part = part * factor
        if r or s:
            part = part * _call("exp", _simplify(r * Expr("x", 0) + s))
        part = part * abs(c.numerator) / c.denominator
        out = out - part if c < 0 else out + part
    return _simplify(out)


def delay_formulas(f, delay, t0, history, count=3):
    """The solution of y'(t) = f(t, y(t), y(t - delay)) as formulas, one for each step of the length of the delay.

    Parameters
    ----------
    f : function
        A function of t, y(t) and y(t - delay), as for solve_dde. y(t) may only be multiplied with a constant number, and the rest can be anything.
    delay : number
        The delay.
    t0 : number
        Where the solution starts.
    history : number or function
        What y was before, as a formula.
    count : int, optional
        How many steps.

    Returns
    -------
    list of function
        The first one is right from t0 to t0 + delay, the next one from there to t0 + 2*delay, and so on.

    Raises
    ------
    ValueError
        If f isn't of this kind, or no formula is found for an antiderivative.

    See Also
    --------
    solve_dde : Numbers for any equation.
    antiderivative : What each step needs.

    Notes
    -----
    In the first step y(t - delay) is the history, so the equation is an ordinary one that can be solved. That gives y(t - delay) for the next step.

    Examples
    --------
    >>> for y in delay_formulas(lambda t, y, late: -late, 1, 0, 1):
    ...     print(y)
    lambda t: 1 - t
    lambda t: t**2/2 - 2*t + 1.5
    lambda t: 1.5*t**2 - t**3/6 - 4*t + Num(17)/6
    >>> delay_formulas(lambda t, y, late: late - y, 1, 0, 0, count=2)
    [lambda t: 0, lambda t: 0]
    """
    if not _is_function(f) or _arity(f) != 3:
        raise ValueError("f must be a function of t, y(t) and y(t - delay)")
    delay, t0 = Num(delay), Num(t0)
    if not delay.is_real() or delay <= 0:
        raise ValueError("the delay must be a positive number")
    if not isinstance(count, int) or count < 1:
        raise ValueError("count must be a whole number, 1 or more")
    tree = _traced(f, 3, "f")
    if isinstance(tree, list):
        raise ValueError("this is for one unknown function")
    rate = _slope(tree, 1)
    if _ids(rate):
        raise ValueError("y(t) may only be multiplied with a constant number")
    a, t = Num(_evaluate(rate, [], {})), Expr("x", 0)
    rest = _put(tree, [t, _K(0), Expr("x", 2)], {})
    if _is_function(history):
        before = _traced(history, 1, "the history")
        if isinstance(before, list):
            raise ValueError("this is for one unknown function")
    else:
        before = _K(Num(history))
    def at(tree, place):
        return _simplify(_put(tree, [_K(place)], {}))

    def grown(time):
        return _call("exp", _simplify(a * time)) if a else _K(1)
    low, value, out = t0, at(before, t0), []
    for _ in range(count):
        push = _put(rest, [t, _K(0), _put(before, [t - delay], {})], {})
        own = _joined(_antiderivative(_joined(push * grown(-t)), 0) * grown(t))                     # one solution of the equation. The others have some exp(a*t) more
        tree = _joined(own + (value - at(own, low)) * grown(t - low))
        out.append(_Formula(tree, ["t"]))
        low, before = low + delay, tree
        value = at(tree, low)
    return out
